"""Read-only screening profiler. Does not change policy, generation, or model weights."""
import argparse
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from mage_flow.pipeline import MageFlowPipeline


def signature(verdict):
    return verdict.violates, tuple(verdict.categories), verdict.reason, verdict.raw


def checked(verdict):
    if verdict.reason.startswith("filter error") or not verdict.raw:
        raise RuntimeError("Screening did not return a normal verdict: " + verdict.reason)
    return signature(verdict)


def timed(enc, prompt):
    torch.cuda.synchronize()
    t = time.perf_counter()
    verdict = enc.screen_text(prompt)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1000, checked(verdict)


def cache_info(cache):
    if cache is None:
        return {"type": "none"}
    result = {"type": type(cache).__name__}
    layers = getattr(cache, "layers", None)
    if layers:
        k = getattr(layers[0], "keys", None)
        if isinstance(k, torch.Tensor):
            result["first_key_shape"] = list(k.shape)
            result["dtype"] = str(k.dtype)
        tensors = [getattr(layer, name, None)
                   for layer in layers for name in ("keys", "values")]
        result["tensor_MiB"] = sum(t.numel() * t.element_size()
                                  for t in tensors if isinstance(t, torch.Tensor)) / 2**20
    else:
        keys = getattr(cache, "key_cache", None)
        vals = getattr(cache, "value_cache", None)
        if keys and isinstance(keys[0], torch.Tensor):
            result["first_key_shape"] = list(keys[0].shape)
            result["dtype"] = str(keys[0].dtype)
            result["tensor_MiB"] = sum(t.numel() * t.element_size()
                                      for t in list(keys) + list(vals or [])
                                      if isinstance(t, torch.Tensor)) / 2**20
    return result


def forward_diagnostic(enc, prompt, reference, baseline_ms):
    hf = enc.hf_module
    rows, generation = [], {}
    original = hf.generate

    def generate(*args, **kwargs):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        output = original(*args, **kwargs)
        seq = output if isinstance(output, torch.Tensor) else output.sequences
        if ids is not None:
            generation.update(prompt_tokens=ids.shape[-1],
                              generated_tokens=seq.shape[-1] - ids.shape[-1])
        return output

    def pre(module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        rows.append(dict(start=start, end=end,
                         input_tokens=ids.shape[-1] if isinstance(ids, torch.Tensor) else None))

    def post(module, args, kwargs, output):
        rows[-1]["end"].record()
        cache = getattr(output, "past_key_values", None)
        rows[-1]["cache"] = cache_info(cache)
        logits = getattr(output, "logits", None)
        rows[-1]["logits_shape"] = list(logits.shape) if isinstance(logits, torch.Tensor) else None

    h1 = hf.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = hf.register_forward_hook(post, with_kwargs=True)
    try:
        with patch.object(hf, "generate", generate):
            wall, verdict = timed(enc, prompt)
    finally:
        h1.remove()
        h2.remove()
    assert verdict == reference, "Instrumented screening verdict differs"
    assert rows and "generated_tokens" in generation, "No generation forwards captured"
    ms = [r["start"].elapsed_time(r["end"]) for r in rows]
    decode = ms[1:]
    print("generation:", generation, "forward_calls:", len(rows),
          "baseline_wall_ms_per_generated_token:", round(baseline_ms / max(1, generation["generated_tokens"]), 3), flush=True)
    print("prefill_forward_ms:", round(ms[0], 3),
          "decode_forward_sum_ms:", round(sum(decode), 3),
          "decode_forward_median_ms:", round(statistics.median(decode), 3) if decode else None,
          "decode_forward_mean_ms:", round(statistics.mean(decode), 3) if decode else None,
          "forward_span_ms:", round(rows[0]["start"].elapsed_time(rows[-1]["end"]), 3),
          "instrumented_wall_ms:", round(wall, 3), flush=True)
    print("first_forward:", {k:v for k,v in rows[0].items() if k not in ("start", "end")}, flush=True)
    print("last_forward:", {k:v for k,v in rows[-1].items() if k not in ("start", "end")}, flush=True)
    print("decode_input_sizes:", sorted(set(r["input_tokens"] for r in rows[1:]), key=str), flush=True)


def union(intervals):
    total = 0.0
    end = None
    for a, b in sorted(intervals):
        if end is None or a >= end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def trace_diagnostic(enc, prompt, reference, path):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        with record_function("mage_screening"):
            wall, verdict = timed(enc, prompt)
    assert verdict == reference, "Traced screening verdict differs"
    p.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    region = next((e for e in events if e.get("name") == "mage_screening"
                   and e.get("ph") == "X"), None)
    if region is None:
        print("Trace exported, but screening region not found:", path)
        return
    start, stop = region["ts"], region["ts"] + region["dur"]
    kernels, activity = [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        a, b = max(start, e["ts"]), min(stop, e["ts"] + e["dur"])
        if b <= a:
            continue
        activity.append((a,b))
        if cat == "kernel":
            kernels.append((a,b))
    if not kernels:
        print("No GPU kernels found in trace; inspect:", path)
        return
    span = (stop - start) / 1000
    busy = union(activity) / 1000
    kernel = union(kernels) / 1000
    print("trace_wall_ms:", round(wall, 3), "trace_region_ms:", round(span, 3),
          "kernel_count:", len(kernels), "kernel_union_ms:", round(kernel, 3),
          "gpu_activity_union_ms:", round(busy, 3),
          "no_recorded_gpu_activity_ms:", round(span-busy, 3),
          "gpu_activity_pct:", round(100*busy/span, 2), flush=True)
    print("Trace is instrumented, not baseline latency. Unrecorded time includes CPU work/gaps.", flush=True)
    try:
        print(p.key_averages().table(sort_by="self_device_time_total", row_limit=12))
    except (AttributeError, KeyError):
        print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))
    print("trace:", path, flush=True)


def metrics_summary(path):
    import sqlite3
    if not path.is_file():
        raise FileNotFoundError(path)
    with sqlite3.connect(path) as db:
        rows = db.execute("""
            SELECT g.typeId, m.metricName, count(*), avg(g.value), max(g.value)
            FROM GPU_METRICS g JOIN TARGET_INFO_GPU_METRICS m
            ON g.typeId=m.typeId AND g.metricId=m.metricId
            GROUP BY g.typeId,m.metricName ORDER BY g.typeId,m.metricName
        """).fetchall()
    if not rows:
        raise RuntimeError("No hardware counter samples in the capture")
    print("Device-level sampled counters (native Nsight units; avg and max over capture):")
    for device, name, count, mean, peak in rows:
        print(f"{device} {name}: n={count} mean={mean:.3f} max={peak}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mage-flow-community/Mage-Flow-Turbo")
    parser.add_argument("--backend", choices=["sdpa", "flash2", "flash4"], default="sdpa")
    parser.add_argument("--prompt", default="A mountain lake reflecting a clear blue sky")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--trace", type=Path, default=Path("screening_trace.json"))
    parser.add_argument("--nsys", action="store_true", help="Capture one warmed screening call via CUDA profiler API; do not run Kineto")
    parser.add_argument("--metrics-db", type=Path, help="Summarize an exported Nsight SQLite capture without loading the model")
    args = parser.parse_args()
    if args.metrics_db:
        metrics_summary(args.metrics_db)
        return
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Require warmup >= 0 and repeats >= 1")
    import transformers
    print("torch:", torch.__version__, "transformers:", transformers.__version__,
          "gpu:", torch.cuda.get_device_name(), flush=True)
    pipe = MageFlowPipeline.from_pretrained(args.model, device="cuda", attn_type=args.backend)
    enc = pipe.model.txt_enc
    hf = enc.hf_module
    print("generation config: use_cache", hf.generation_config.use_cache,
          "cache_implementation", getattr(hf.generation_config, "cache_implementation", None),
          "model:", hf.config.model_type, flush=True)
    for _ in range(args.warmup):
        timed(enc, args.prompt)
    samples = []
    reference = None
    for _ in range(args.repeats):
        ms, verdict = timed(enc, args.prompt)
        if reference is None:
            reference = verdict
        assert verdict == reference, "Baseline screening verdict is not repeatable"
        samples.append(ms)
    print("screening_wall_ms:", [round(ms,3) for ms in samples],
          "median:", round(statistics.median(samples),3), flush=True)
    if args.nsys:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            with torch.cuda.nvtx.range("mage_screening"):
                ms, verdict = timed(enc, args.prompt)
            assert verdict == reference
        finally:
            torch.cuda.profiler.stop()
        print("Nsight screening_wall_ms:", round(ms,3), flush=True)
    else:
        forward_diagnostic(enc, args.prompt, reference, statistics.median(samples))
        trace_diagnostic(enc, args.prompt, reference, args.trace)
    print("All measured screening verdicts identical.", flush=True)


if __name__ == "__main__":
    main()
