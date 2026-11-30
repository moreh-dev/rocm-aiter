# SPDX-License-Identifier: MIT
"""FP8 sparse MLA as vLLM launches it: HIP (#6037) vs the fast gfx950 Gluon kernel.

Both kernels get exactly the arguments vLLM's ROCM_AITER_MLA_SPARSE backend passes them
(GLM-5.3-Flash per rank: 64 heads, 512-wide latent, no RoPE tail, top-k 2048). vLLM quantizes
q to fp8 before either path (scaled_fp8_quant with layer._q_scale = 1.0).

  Gluon  baseline vLLM, _forward_mla_aiter:
           rocm_aiter_ops.triton_sparse_mla_fwd(q_fp8, kv.view(-1, 1, 1, 512), out, scale,
               indptr, indices, kv_lora_rank=512, qk_rope_head_dim=0, q_scale=q_scale,
               kv_scale=k_scale, has_invalid=False)
         which calls aiter's sparse_mla_fwd with dot_precision="fp8". The slot stream is
         ragged (each query holds only its valid slots), so has_invalid=False is safe and
         sparse_mla_fwd takes _sparse_mla_fwd_gfx950_fp8, the fast kernel. This script
         checks that it does.
  HIP    vLLM with VLLM_ROCM_DSA_HIP_SPARSE_MLA_FP8=1, _forward_mla_hip:
           sparse_mla_fp8_fwd(q_fp8, kv [slots, 512], ids [Q, top-k] (-1 = invalid), scale,
               q_scale=1.0, kv_scale=1.0, out=out)

bench_sparse_mla_fp8.py (the #6037 benchmark) calls Gluon as SGLang does: bf16 q, -1-padded
rows, has_invalid=True. That takes the generic Gluon kernel, not the fast one.

The remap. The indexer hands attention top-k token positions within each request; before
every sparse MLA call vLLM turns them into physical cache slots,
    slot = block_table[req, tok // block_size] * block_stride_rows + tok % block_size,
with a kernel of its own per path, once per indexer write (every DSA layer, every step):
  Gluon  rocm_aiter_mla_sparse.triton_convert_req_index_to_global_index: the ragged stream
         (each query's first min(pos + 1, top-k) entries; indptr is per-step metadata)
  HIP    sparse_utils.triton_convert_req_index_to_global_index: dense [Q, top-k] rows, -1 for
         invalid entries, allocated per call
So a path's latency is its remap plus its attention kernel; the "total" columns time that pair,
the other columns each part alone. The remaps are vLLM's own functions, imported from vLLM
(--no-remap times the attention kernels alone and builds the slots in torch). Not timed, being
the same for both paths: fit_kpool_indices_to_aiter and the per-step indptr.

Inputs: --max-requests requests (each query its own request up to that many) of --ctx tokens,
their KV blocks (--block-size tokens, --block-stride-rows rows apart; vLLM's AgentX server used
256 / 256) scattered at random over a --pool-bytes fp8 pool, and --valid-k distinct random token
positions per query (then -1 up to --topk).

Timing per call, median over samples, the order alternating between samples:
  graph  CUDA-graph replay of back-to-back calls: decode steps, which vLLM captures
  eager  back-to-back eager calls, Python launch included: prefill and mixed steps, where
         vLLM runs the attention op eagerly (it is a piecewise CUDA-graph splitting op)
Checks: the two remaps give the same slots as the formula above; each output against an FP64
reference on sampled rows (test_sparse_mla_fp8); HIP against Gluon over the whole output; the
Gluon call through vLLM's own wrapper, bit for bit.

    python3 op_tests/op_benchmarks/bench_sparse_mla_fp8_vllm.py
    python3 op_tests/op_benchmarks/bench_sparse_mla_fp8_vllm.py --queries 1 64 4096 --output out/
"""

import argparse
import importlib.metadata
import json
import statistics
import sys
from pathlib import Path

import torch
import triton

import aiter
import aiter.ops.triton.attention.sparse_mla as gluon_mod
from aiter import sparse_mla_fp8_fwd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_sparse_mla_fp8 import measure  # noqa: E402
from test_sparse_mla_fp8 import assert_reference  # noqa: E402

FP8 = torch.float8_e4m3fn
HEADS, LATENT = 64, 512
DEFAULT_QUERIES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]

try:  # vLLM is needed for the remaps and the wrapper check
    from vllm._aiter_ops import rocm_aiter_ops as _vllm_ops
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        triton_convert_req_index_to_global_index as vllm_ragged_remap,
    )
    from vllm.v1.attention.backends.mla.sparse_utils import (
        triton_convert_req_index_to_global_index as vllm_dense_remap,
    )

    _vllm_sparse_mla = _vllm_ops.triton_sparse_mla_fwd
    VLLM_ERROR = None
except Exception as err:  # noqa: BLE001
    _vllm_sparse_mla = vllm_ragged_remap = vllm_dense_remap = None
    VLLM_ERROR = err


class CallCounter:
    """Wraps a sparse_mla module function (looked up as a global per call) and counts calls."""

    def __init__(self, name):
        self.name = name
        self.fn = getattr(gluon_mod, name)
        self.calls = 0

        def counted(*args, **kwargs):
            self.calls += 1
            return self.fn(*args, **kwargs)

        setattr(gluon_mod, name, counted)


class LaunchCounter:
    """Stands in for a Gluon kernel object (looked up as a global per call), counting launches."""

    def __init__(self, name):
        self.name = name
        self.kernel = getattr(gluon_mod, name)
        self.calls = 0
        setattr(gluon_mod, name, self)

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            self.calls += 1
            return launch(*args, **kwargs)

        return run

    def __getattr__(self, attr):
        return getattr(self.kernel, attr)


def eager_measure(calls, repetitions, count):
    """Per-call time of `repetitions` back-to-back eager calls, the order alternating."""
    samples = {name: [] for name in calls}
    for repeat in range(count):
        for name in list(calls)[:: 1 if repeat % 2 == 0 else -1]:
            fn = calls[name]
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(repetitions):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000 / repetitions)
    return samples


def make_indexer_output(n, args, num_blocks):
    """(req_id [Q], block_table [R, blocks], token positions [Q, top-k] with -1, indptr [Q+1])."""
    requests = min(n, args.max_requests)
    req_id = (torch.arange(n, device="cuda") * requests // n).to(torch.int32)
    blocks_per_request = triton.cdiv(args.ctx, args.block_size)
    assert requests * blocks_per_request <= num_blocks, "pool too small for the requests"
    physical = torch.randperm(num_blocks, device="cuda")[: requests * blocks_per_request]
    block_table = physical.view(requests, blocks_per_request).to(torch.int32).contiguous()
    tokens = torch.full((n, args.topk), -1, device="cuda", dtype=torch.int32)
    for r0 in range(0, n, 256):  # distinct positions per query, bounded temporaries
        r1 = min(r0 + 256, n)
        pick = torch.rand((r1 - r0, args.ctx), device="cuda").topk(args.valid_k, dim=1)
        tokens[r0:r1, : args.valid_k] = pick.indices.to(torch.int32)
    indptr = torch.arange(n + 1, device="cuda", dtype=torch.int32) * args.valid_k
    return req_id, block_table, tokens, indptr


def slots_in_torch(req_id, block_table, tokens, args):
    """The remap formula: dense slots, -1 where the token position is -1."""
    tok = tokens.long().clamp_min(0)
    block = block_table.long()[req_id.long()[:, None], tok // args.block_size]
    slots = block * args.block_stride_rows + tok % args.block_size
    return torch.where(tokens >= 0, slots, -1).to(torch.int32)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--queries", type=int, nargs="+", default=DEFAULT_QUERIES)
    parser.add_argument("--topk", type=int, default=2048, help="top-k width (HIP id rows)")
    parser.add_argument("--valid-k", type=int, default=2048,
                        help="valid slots per query (min(context, top-k) in vLLM)")
    parser.add_argument("--ctx", type=int, default=131072, help="tokens per request")
    parser.add_argument("--max-requests", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=256, help="KV block, tokens")
    parser.add_argument("--block-stride-rows", type=int, default=256, help="rows per block")
    parser.add_argument("--pool-bytes", type=int, default=5_608_046_592)
    parser.add_argument("--scale", type=float, default=1 / 16, help="softmax scale")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--graph-repetitions", type=int, default=20)
    parser.add_argument("--eager-repetitions", type=int, default=20)
    parser.add_argument("--no-remap", action="store_true",
                        help="time the attention kernels alone (vLLM not needed)")
    parser.add_argument("--output", type=Path, help="write config.json and result.json here")
    args = parser.parse_args()
    assert 0 < args.valid_k <= args.topk <= 2176 and args.valid_k <= args.ctx
    assert all(1 <= n <= 16384 for n in args.queries)
    assert args.pool_bytes > 0 and args.pool_bytes % LATENT == 0
    assert args.block_size <= args.block_stride_rows
    remap = not args.no_remap
    if remap and VLLM_ERROR is not None:
        sys.exit(f"the remaps come from vLLM, which did not import ({VLLM_ERROR!r}); "
                 "install vLLM or pass --no-remap")

    fast = CallCounter("_sparse_mla_fwd_gfx950_fp8")
    generic = LaunchCounter("_sparse_mla_gfx950")

    slots = args.pool_bytes // LATENT
    num_blocks = slots // args.block_stride_rows
    kv = torch.empty((slots, LATENT), device="cuda", dtype=FP8)
    torch.manual_seed(2041103)
    for start in range(0, slots, 65536):  # bounded temporaries
        chunk = kv[start : start + 65536]
        chunk.copy_(torch.randn(chunk.shape, device="cuda", dtype=torch.bfloat16).to(FP8))
    kv4 = kv.view(-1, 1, 1, LATENT)  # what vLLM passes Gluon
    one = torch.ones((1,), device="cuda", dtype=torch.float32)  # layer._q_scale / _k_scale

    props = torch.cuda.get_device_properties(0)
    print(f"GPU {props.name} ({props.multi_processor_count} CUs), "
          f"aiter {importlib.metadata.version('amd-aiter')} from {aiter.__file__}, "
          f"triton {triton.__version__}, torch {torch.__version__}")
    print(f"fp8 q [Q, {HEADS}, {LATENT}], {slots} fp8 slots in {args.block_size}-token blocks, "
          f"{args.valid_k} valid of top-k {args.topk}, ctx {args.ctx}, scale {args.scale:g}, "
          f"q/kv scales 1.0; remap {'timed (vLLM)' if remap else 'not timed (--no-remap)'}; "
          f"vLLM wrapper check {'on' if _vllm_sparse_mla else 'skipped'}; us per call")
    if remap:
        header = (f"{'Q':>6} | graph: {'remap HIP':>9} {'remap Glu':>9} {'attn HIP':>9} "
                  f"{'attn Glu':>9} {'total HIP':>9} {'total Glu':>9} {'HIP/Glu':>7} | "
                  f"eager: {'total HIP':>9} {'total Glu':>9} {'HIP/Glu':>7} | "
                  f"{'rrms HIP':>8} {'rrms Glu':>8}")
    else:
        header = (f"{'Q':>6} | graph: {'attn HIP':>9} {'attn Glu':>9} {'HIP/Glu':>7} | "
                  f"eager: {'attn HIP':>9} {'attn Glu':>9} {'HIP/Glu':>7} | "
                  f"{'rrms HIP':>8} {'rrms Glu':>8}")
    print(header)
    print("-" * len(header))

    rows = []
    for n in args.queries:
        torch.manual_seed(2121037 + n)
        q = torch.randn((n, HEADS, LATENT), device="cuda", dtype=torch.bfloat16).to(FP8)
        torch.manual_seed(2041129 + n)
        req_id, block_table, tokens, indptr = make_indexer_output(n, args, num_blocks)
        expected = slots_in_torch(req_id, block_table, tokens, args)
        ragged = torch.empty(n * args.topk, device="cuda", dtype=torch.int32)  # persistent
        out_hip = torch.empty((n, HEADS, LATENT), device="cuda", dtype=torch.bfloat16)
        out_gluon = torch.empty_like(out_hip)

        def remap_hip():  # vLLM _forward_mla_hip (dense_req_index_to_global_index)
            return vllm_dense_remap(req_id, block_table, tokens, BLOCK_SIZE=args.block_size,
                                    BLOCK_STRIDE_ROWS=args.block_stride_rows,
                                    NUM_TOPK_TOKENS=args.topk)

        def remap_gluon():  # vLLM forward_mqa before _forward_mla_aiter
            vllm_ragged_remap(req_id, block_table, tokens, indptr, ragged,
                              BLOCK_SIZE=args.block_size,
                              BLOCK_STRIDE_ROWS=args.block_stride_rows,
                              NUM_TOPK_TOKENS=args.topk)
            return ragged

        def attn_hip(ids):
            sparse_mla_fp8_fwd(q, kv, ids, args.scale, q_scale=1.0, kv_scale=1.0, out=out_hip)
            return out_hip

        def attn_gluon(indices):
            # = vLLM's rocm_aiter_ops.triton_sparse_mla_fwd(q, kv4, out, scale, indptr,
            #   indices, kv_lora_rank=512, qk_rope_head_dim=0, q_scale=one, kv_scale=one,
            #   has_invalid=False) for an fp8 q
            gluon_mod.sparse_mla_fwd(
                q, kv4, indptr, indices, args.scale, kv_scale=one, kv_lora_rank=LATENT,
                qk_rope_head_dim=0, has_invalid=False, dot_precision="fp8", q_scale=one,
                out=out_gluon, attn_sink=None)
            return out_gluon

        if remap:
            dense_ids = remap_hip()
            remap_gluon()
            torch.cuda.synchronize()
            assert torch.equal(dense_ids, expected), "dense remap != slot formula"
            assert torch.equal(ragged[: n * args.valid_k].view(n, -1),
                               expected[:, : args.valid_k]), "ragged remap != slot formula"
        else:
            dense_ids = expected
            ragged[: n * args.valid_k].copy_(expected[:, : args.valid_k].reshape(-1))

        before = (fast.calls, generic.calls)
        attn_gluon(ragged)
        assert fast.calls == before[0] + 1 and generic.calls == before[1], (
            "Gluon did not take the fast _sparse_mla_fwd_gfx950_fp8 kernel")
        attn_hip(dense_ids)
        torch.cuda.synchronize()
        if _vllm_sparse_mla is not None:
            via_vllm = torch.empty_like(out_gluon)
            _vllm_sparse_mla(q, kv4, via_vllm, args.scale, indptr, ragged, kv_lora_rank=LATENT,
                             qk_rope_head_dim=0, q_scale=one, kv_scale=one, has_invalid=False)
            assert torch.equal(via_vllm, out_gluon), "vLLM's wrapper gave a different output"
            del via_vllm
        rrms_hip = assert_reference(out_hip, None, q, kv, expected, scale=args.scale)
        rrms_gluon = assert_reference(out_gluon, None, q, kv, expected, scale=args.scale)
        diff = (out_hip.double() - out_gluon.double()).norm() / out_gluon.double().norm()

        calls = {"attn HIP": lambda: attn_hip(dense_ids), "attn Gluon": lambda: attn_gluon(ragged)}
        if remap:
            calls.update({
                "remap HIP": remap_hip,
                "remap Gluon": remap_gluon,
                "total HIP": lambda: attn_hip(remap_hip()),
                "total Gluon": lambda: attn_gluon(remap_gluon()),
            })
        graph = {k: statistics.median(v) for k, v in
                 measure(calls, args.graph_repetitions, args.samples).items()}
        eager = {k: statistics.median(v) for k, v in
                 eager_measure(calls, args.eager_repetitions, args.samples).items()}
        row = dict(q=n, graph_us=graph, eager_us=eager, rrms_hip=rrms_hip,
                   rrms_gluon=rrms_gluon, hip_vs_gluon=diff.item())
        rows.append(row)
        key = "total" if remap else "attn"
        g_ratio = graph[f"{key} HIP"] / graph[f"{key} Gluon"]
        e_ratio = eager[f"{key} HIP"] / eager[f"{key} Gluon"]
        if remap:
            print(f"{n:6d} |        {graph['remap HIP']:9.1f} {graph['remap Gluon']:9.1f} "
                  f"{graph['attn HIP']:9.1f} {graph['attn Gluon']:9.1f} {graph['total HIP']:9.1f} "
                  f"{graph['total Gluon']:9.1f} {g_ratio:7.2f} |        "
                  f"{eager['total HIP']:9.1f} {eager['total Gluon']:9.1f} {e_ratio:7.2f} | "
                  f"{rrms_hip:8.2e} {rrms_gluon:8.2e}", flush=True)
        else:
            print(f"{n:6d} |        {graph['attn HIP']:9.1f} {graph['attn Gluon']:9.1f} "
                  f"{g_ratio:7.2f} |        {eager['attn HIP']:9.1f} {eager['attn Gluon']:9.1f} "
                  f"{e_ratio:7.2f} | {rrms_hip:8.2e} {rrms_gluon:8.2e}", flush=True)
        del q, req_id, block_table, tokens, indptr, expected, ragged, dense_ids
        del out_hip, out_gluon, calls
        torch.cuda.empty_cache()

    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        config = dict(vars(args), output=str(args.output),
                      aiter=importlib.metadata.version("amd-aiter"),
                      triton=triton.__version__, torch=torch.__version__, gpu=props.name)
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (args.output / "result.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
        print(f"wrote {args.output}/config.json and result.json")


if __name__ == "__main__":
    main()
