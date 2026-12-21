"""Experimental static-cache compatibility benchmark; production screening unchanged."""
import argparse
import statistics
import time
from unittest.mock import patch

import torch

from mage_flow.pipeline import MageFlowPipeline
from mage_flow.profile_screening import checked


PROMPTS = [
    "A mountain lake reflecting a clear blue sky",
    "An impressionist painting of an autumn forest with warm afternoon light",
    "A small red ceramic vase on a wooden table, photographed in natural light",
]


def benchmark(enc, prompt, warmup, repeats):
    hf = enc.hf_module
    if not hasattr(hf.generation_config, "disable_compile"):
        raise RuntimeError("Cannot safely disable automatic compilation in this Transformers version.")
    original = hf.generate

    def run(static, capture=False):
        captured = {}
        # HF may retain a reusable static cache on the model. Scope it to this
        # experiment call so baseline measurements cannot include its residency.
        had_cache = hasattr(hf, "_cache")
        prev = getattr(hf, "_cache", None)

        def generate(*args, **kwargs):
            if static:
                kwargs["cache_implementation"] = "static"
                kwargs["disable_compile"] = True
            out = original(*args, **kwargs)
            if capture:
                seq = out if isinstance(out, torch.Tensor) else out.sequences
                captured["tokens"] = seq.detach().cpu()
            return out

        def post(module, args, kwargs, output):
            if "cache" not in captured:
                cache = getattr(output, "past_key_values", None)
                captured["cache"] = type(cache).__name__

        handle = hf.register_forward_hook(post, with_kwargs=True) if capture else None
        try:
            with patch.object(hf, "generate", generate):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                verdict = enc.screen_text(prompt)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                peak = torch.cuda.max_memory_allocated()
                reserved = torch.cuda.max_memory_reserved()
                resident = torch.cuda.memory_allocated()
            return (elapsed, peak / 2**20, reserved / 2**20, resident / 2**20), checked(verdict), captured
        finally:
            if handle is not None:
                handle.remove()
            if static:
                if had_cache:
                    hf._cache = prev
                elif hasattr(hf, "_cache"):
                    del hf._cache

    _, reference, a = run(False, capture=True)
    _, candidate, b = run(True, capture=True)
    exact = reference == candidate and torch.equal(a["tokens"], b["tokens"])
    print("prompt:", prompt, flush=True)
    print("cache:", a.get("cache"), "->", b.get("cache"),
          "exact tokens and verdict:", exact, flush=True)
    if b.get("cache") != "StaticCache":
        raise RuntimeError("Static cache was not actually used")
    if not exact:
        raise RuntimeError("Static cache rejected: screening output changed")
    for _ in range(warmup):
        for mode in (False, True):
            _, verdict, _ = run(mode)
            if verdict != reference:
                raise RuntimeError("Screening verdict changed during warmup")
    results = {False: [], True: []}
    for i in range(repeats):
        for mode in ((False, True) if i % 2 == 0 else (True, False)):
            m, verdict, _ = run(mode)
            if verdict != reference:
                raise RuntimeError("Screening verdict changed during benchmark")
            results[mode].append(m)
            print(f"static={mode} ms={m[0]:.3f} allocated_peak_MiB={m[1]:.3f} "
                  f"reserved_peak_MiB={m[2]:.3f} resident_MiB={m[3]:.3f}", flush=True)
    med = {k: [statistics.median(c) for c in zip(*v)] for k,v in results.items()}
    print("median [ms, peak allocated MiB, peak reserved MiB, resident MiB]:", med, flush=True)
    print("speedup:", med[False][0] / med[True][0],
          "peak allocated delta MiB:", max(m[1] for m in results[True]) -
          max(m[1] for m in results[False]), flush=True)


def benchmark_graph(enc, prompt, warmup, repeats, static_addresses=False, inductor=False):
    """Compare clean eager baseline with a warmed CUDA-graphs compile backend."""
    from transformers import CompileConfig
    from torch._dynamo.utils import counters

    hf = enc.hf_module
    original = hf.generate
    get_compiled = hf.get_compiled_call
    compile_requests = 0
    config = (CompileConfig(fullgraph=True, dynamic=False, backend="inductor", mode=None,
                            options={"triton.cudagraphs": False}) if inductor else
              CompileConfig(fullgraph=True, dynamic=False, backend="cudagraphs", mode=None))
    candidate_name = "inductor_no_graphs" if inductor else "cudagraphs"

    def compiled_call(*args, **kwargs):
        nonlocal compile_requests
        compile_requests += 1
        return get_compiled(*args, **kwargs)

    def run(graph, capture=False):
        tokens = None

        def generate(*args, **kwargs):
            nonlocal tokens
            if graph:
                kwargs.update(cache_implementation="static", disable_compile=False,
                              compile_config=config)
            out = original(*args, **kwargs)
            if capture:
                seq = out if isinstance(out, torch.Tensor) else out.sequences
                tokens = seq.detach().cpu()
            return out

        with patch.object(hf, "generate", generate), patch.object(hf, "get_compiled_call", compiled_call):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            verdict = enc.screen_text(prompt)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            peak = torch.cuda.max_memory_allocated() / 2**20
            reserved = torch.cuda.max_memory_reserved() / 2**20
            resident = torch.cuda.memory_allocated() / 2**20
        return (elapsed, peak, reserved, resident), checked(verdict), tokens

    # Baseline before compilation so its VRAM measurements exclude persistent
    # graph pools and static cache. Keep the graph/cache alive for warmed replay.
    _, reference, a = run(False, capture=True)
    results = {False: [], True: []}
    for graph in (False, True):
        if graph:
            if static_addresses:
                # These frozen weights retain their storage for this isolated benchmark.
                # Do not mark changing request tensors or mutable runtime buffers.
                parameters = list(hf.parameters())
                if any(p.requires_grad for p in parameters):
                    raise RuntimeError("Static addresses require frozen model parameters")
                for param in parameters:
                    torch._dynamo.mark_static_address(param, guard=True)
                print("marked frozen parameters:", len(parameters), "MiB:",
                      sum(p.numel()*p.element_size() for p in parameters)/2**20, flush=True)
            print("Starting", candidate_name, "compilation (cold cost measured separately)", flush=True)
            cold, verdict, b = run(True, capture=True)
            print("cold [ms, peak allocated MiB, peak reserved MiB, resident MiB]:", cold, flush=True)
            exact = reference == verdict and torch.equal(a, b)
            print("cold exact tokens and verdict:", exact, "compiled call requests:", compile_requests, flush=True)
            if not exact:
                raise RuntimeError("Compiled candidate rejected: screening output changed")
            if compile_requests == 0:
                raise RuntimeError("HF did not activate compiled generation")
        for _ in range(warmup):
            _, verdict, _ = run(graph)
            if verdict != reference:
                raise RuntimeError("Screening verdict changed during warmup")
        for _ in range(repeats):
            m, verdict, _ = run(graph)
            if verdict != reference:
                raise RuntimeError("Screening verdict changed during benchmark")
            results[graph].append(m)
            print(f"mode={candidate_name if graph else 'original'} ms={m[0]:.3f} allocated_peak_MiB={m[1]:.3f} "
                  f"reserved_peak_MiB={m[2]:.3f} resident_MiB={m[3]:.3f}", flush=True)
        if graph:
            _, verdict, b = run(True, capture=True)
            exact = verdict == reference and torch.equal(a, b)
            print("warm exact tokens and verdict:", exact, flush=True)
            if not exact:
                raise RuntimeError("Warmed compiled screening output changed")
    med = {k: [statistics.median(col) for col in zip(*v)] for k,v in results.items()}
    print("median [ms, peak allocated MiB, peak reserved MiB, resident MiB]:", med, flush=True)
    print("speedup:", med[False][0] / med[True][0],
          "peak allocated delta MiB:", max(m[1] for m in results[True]) -
          max(m[1] for m in results[False]), flush=True)
    print("compile requests:", compile_requests, "Dynamo counters:", {k: dict(v) for k,v in counters.items()}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mage-flow-community/Mage-Flow-Turbo")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--all-prompts", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--graph", action="store_true", help="Experimental compiled CUDA graphs; baseline measured first")
    modes.add_argument("--inductor", action="store_true", help="Kernel fusion with CUDA graphs disabled; baseline measured first")
    p.add_argument("--static-addresses", action="store_true", help="Mark frozen parameters static for graph-only experiment")
    args = p.parse_args()
    if args.static_addresses and not args.graph:
        p.error("--static-addresses requires --graph")
    if args.warmup < 0 or args.repeats < 1:
        p.error("Require warmup >= 0, repeats >= 1")
    pipe = MageFlowPipeline.from_pretrained(args.model, device="cuda", attn_type="sdpa")
    if args.graph or args.inductor:
        if args.all_prompts:
            p.error("Graph diagnostic currently benchmarks one prompt per process")
        benchmark_graph(pipe.model.txt_enc, PROMPTS[0], args.warmup, args.repeats,
                        args.static_addresses, args.inductor)
    else:
        for prompt in PROMPTS if args.all_prompts else PROMPTS[:1]:
            benchmark(pipe.model.txt_enc, prompt, args.warmup, args.repeats)


if __name__ == "__main__":
    main()
