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

Each query gets --valid-k random valid slots out of a --pool-bytes fp8 pool, the same set for
both kernels (Gluon: those slots ragged; HIP: those slots then -1 up to --topk). The index
remaps that build the two layouts are not timed: vLLM runs them once per indexer write.

Timing per call, median over samples, the order alternating between samples:
  graph  CUDA-graph replay of back-to-back calls: decode steps, which vLLM captures
  eager  back-to-back eager calls, Python launch included: prefill and mixed steps, where
         vLLM runs the attention op eagerly (it is a piecewise CUDA-graph splitting op)
Accuracy: each output against an FP64 reference on sampled rows (test_sparse_mla_fp8), and
HIP against Gluon over the whole output. If vLLM is importable, the Gluon call is also run
once through vLLM's own wrapper and must match bit for bit.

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

try:
    from vllm._aiter_ops import rocm_aiter_ops as _vllm_ops

    _vllm_sparse_mla = getattr(_vllm_ops, "triton_sparse_mla_fwd", None)
except Exception:  # vLLM is optional
    _vllm_sparse_mla = None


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


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--queries", type=int, nargs="+", default=DEFAULT_QUERIES)
    parser.add_argument("--topk", type=int, default=2048, help="top-k width (HIP id rows)")
    parser.add_argument("--valid-k", type=int, default=2048,
                        help="valid slots per query (min(context, top-k) in vLLM)")
    parser.add_argument("--pool-bytes", type=int, default=5_608_046_592)
    parser.add_argument("--scale", type=float, default=1 / 16, help="softmax scale")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--graph-repetitions", type=int, default=20)
    parser.add_argument("--eager-repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path, help="write config.json and result.json here")
    args = parser.parse_args()
    assert 0 < args.valid_k <= args.topk <= 2176
    assert all(1 <= n <= 16384 for n in args.queries)
    assert args.pool_bytes > 0 and args.pool_bytes % LATENT == 0

    fast = CallCounter("_sparse_mla_fwd_gfx950_fp8")
    generic = LaunchCounter("_sparse_mla_gfx950")

    slots = args.pool_bytes // LATENT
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
    print(f"fp8 q [Q, {HEADS}, {LATENT}], {slots} fp8 slots, {args.valid_k} valid of top-k "
          f"{args.topk}, scale {args.scale:g}, q/kv scales 1.0; times in us per call; "
          f"vLLM wrapper check: {'on' if _vllm_sparse_mla else 'skipped (no vLLM)'}")
    header = (f"{'Q':>6} | {'HIP graph':>10} {'Gluon graph':>11} {'HIP/Gluon':>9} | "
              f"{'HIP eager':>10} {'Gluon eager':>11} {'HIP/Gluon':>9} | "
              f"{'rrms HIP':>9} {'rrms Gluon':>10} {'HIP vs Gluon':>12}")
    print(header)
    print("-" * len(header))

    rows = []
    for n in args.queries:
        torch.manual_seed(2121037 + n)
        q = torch.randn((n, HEADS, LATENT), device="cuda", dtype=torch.bfloat16).to(FP8)
        torch.manual_seed(2041129 + n)
        ids = torch.randint(slots, (n, args.topk), device="cuda", dtype=torch.int32)
        ids[:, args.valid_k :] = -1  # HIP: dense rows, -1 = invalid
        indices = ids[:, : args.valid_k].contiguous().view(-1)  # Gluon: ragged valid slots
        indptr = torch.arange(n + 1, device="cuda", dtype=torch.int32) * args.valid_k
        out_hip = torch.empty((n, HEADS, LATENT), device="cuda", dtype=torch.bfloat16)
        out_gluon = torch.empty_like(out_hip)

        def run_hip(q=q, ids=ids, out=out_hip):
            sparse_mla_fp8_fwd(q, kv, ids, args.scale, q_scale=1.0, kv_scale=1.0, out=out)
            return out

        def run_gluon(q=q, indptr=indptr, indices=indices, out=out_gluon):
            # = vLLM's rocm_aiter_ops.triton_sparse_mla_fwd(q, kv4, out, scale, indptr,
            #   indices, kv_lora_rank=512, qk_rope_head_dim=0, q_scale=one, kv_scale=one,
            #   has_invalid=False) for an fp8 q
            gluon_mod.sparse_mla_fwd(
                q, kv4, indptr, indices, args.scale, kv_scale=one, kv_lora_rank=LATENT,
                qk_rope_head_dim=0, has_invalid=False, dot_precision="fp8", q_scale=one,
                out=out, attn_sink=None)
            return out

        before = (fast.calls, generic.calls)
        run_gluon()
        assert fast.calls == before[0] + 1 and generic.calls == before[1], (
            "Gluon did not take the fast _sparse_mla_fwd_gfx950_fp8 kernel")
        run_hip()
        torch.cuda.synchronize()
        if _vllm_sparse_mla is not None:
            via_vllm = torch.empty_like(out_gluon)
            _vllm_sparse_mla(q, kv4, via_vllm, args.scale, indptr, indices, kv_lora_rank=LATENT,
                             qk_rope_head_dim=0, q_scale=one, kv_scale=one, has_invalid=False)
            assert torch.equal(via_vllm, out_gluon), "vLLM's wrapper gave a different output"
            del via_vllm
        rrms_hip = assert_reference(out_hip, None, q, kv, ids, scale=args.scale)
        rrms_gluon = assert_reference(out_gluon, None, q, kv, ids, scale=args.scale)
        diff = (out_hip.double() - out_gluon.double()).norm() / out_gluon.double().norm()
        hip_vs_gluon = diff.item()

        calls = {"HIP": run_hip, "Gluon": run_gluon}
        graph = {k: statistics.median(v) for k, v in
                 measure(calls, args.graph_repetitions, args.samples).items()}
        eager = {k: statistics.median(v) for k, v in
                 eager_measure(calls, args.eager_repetitions, args.samples).items()}
        row = dict(q=n, hip_graph_us=graph["HIP"], gluon_graph_us=graph["Gluon"],
                   hip_eager_us=eager["HIP"], gluon_eager_us=eager["Gluon"],
                   rrms_hip=rrms_hip, rrms_gluon=rrms_gluon, hip_vs_gluon=hip_vs_gluon)
        rows.append(row)
        print(f"{n:6d} | {graph['HIP']:10.1f} {graph['Gluon']:11.1f} "
              f"{graph['HIP'] / graph['Gluon']:9.2f} | {eager['HIP']:10.1f} "
              f"{eager['Gluon']:11.1f} {eager['HIP'] / eager['Gluon']:9.2f} | "
              f"{rrms_hip:9.2e} {rrms_gluon:10.2e} {hip_vs_gluon:12.2e}", flush=True)
        del q, ids, indices, indptr, out_hip, out_gluon, calls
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
