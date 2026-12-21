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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mage-flow-community/Mage-Flow-Turbo")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--all-prompts", action="store_true")
    args = p.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        p.error("Require warmup >= 0, repeats >= 1")
    pipe = MageFlowPipeline.from_pretrained(args.model, device="cuda", attn_type="sdpa")
    for prompt in PROMPTS if args.all_prompts else PROMPTS[:1]:
        benchmark(pipe.model.txt_enc, prompt, args.warmup, args.repeats)


if __name__ == "__main__":
    main()
