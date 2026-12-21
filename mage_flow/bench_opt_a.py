"""A/B benchmark for request-local packing metadata (no weight changes)."""
import argparse
import os
import statistics
import time

import numpy as np
import torch

from mage_flow.models.mage_flow import MageFlow, MageFlowParams
from mage_flow.models.modules.mage_layers import PackedLayout
from mage_flow.pipeline import MageFlowPipeline
from mage_flow.models.modules._attn_backend import set_attn_backend


def cu(lens):
    return torch.tensor([0, *np.cumsum(lens).tolist()], device="cuda", dtype=torch.int32)


def error(a, b):
    a, b = a.float(), b.float()
    d = a - b
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    return dict(exact=bool(torch.equal(a, b)), finite=finite,
                max_abs=float(d.abs().max()),
                rel_l2=float(d.norm() / a.norm().clamp_min(1e-12)))


@torch.no_grad()
def smoke(opt_b=False, opt_c=False, opt_d=False):
    os.environ["MAGE_FLOW_OPT_D"] = "0"
    os.environ['MAGE_FLOW_OPT_B'] = '0'
    os.environ['MAGE_FLOW_OPT_C'] = '0'
    torch.manual_seed(42)
    params = MageFlowParams(in_channels=128, out_channels=128, context_in_dim=256,
                            hidden_size=128, num_heads=2, depth=2,
                            axes_dim=[16, 24, 24], checkpoint=False)
    model = MageFlow(params).cuda().bfloat16().eval()
    if opt_c:
        model.prepare_packed_qkv()
    for shapes, tl in [([(1, 8, 8)], [17]),
                       ([(1, 8, 8), (1, 4, 12)], [17, 31])]:
        il = [f*h*w for f, h, w in shapes]
        ic, tc = cu(il), cu(tl)
        img = torch.randn(1, sum(il), 128, device="cuda", dtype=torch.bfloat16)
        txt = torch.randn(1, sum(tl), 256, device="cuda", dtype=torch.bfloat16)
        t = torch.full((len(il),), 0.5, device="cuda", dtype=torch.bfloat16)
        layout = PackedLayout.build(ic, tc, sum(il), sum(tl))
        kw = dict(img=img, txt=txt, timesteps=t, img_shapes=[shapes],
                  img_cu_seqlens=ic, txt_cu_seqlens=tc)
        # Check independent reference packing indices, including mixed lengths.
        dest = []
        off_i = off_t = off_j = 0
        for ni, nt in zip(il, tl):
            dest.extend([(off_j + j, off_t + j, "text") for j in range(nt)])
            dest.extend([(off_j + nt + j, off_i + j, "image") for j in range(ni)])
            off_i += ni; off_t += nt; off_j += ni + nt
        assert layout.txt_dest_indices.tolist() == [j for j, _, s in dest if s == "text"]
        assert layout.img_dest_indices.tolist() == [j for j, _, s in dest if s == "image"]
        a, b = model(**kw), model(**kw, packed_layout=layout)
        if opt_b:
            os.environ["MAGE_FLOW_OPT_B"] = "1"
            try:
                c = model(**kw, packed_layout=layout)
            finally:
                os.environ["MAGE_FLOW_OPT_B"] = "0"
            bm = error(b, c)
            print("smoke B", il, tl, bm, flush=True)
            assert bm["finite"] and bm["exact"], "Non-exact fused modulation smoke"
        if opt_c:
            os.environ["MAGE_FLOW_OPT_B"] = "1"
            try:
                c0 = model(**kw, packed_layout=layout)
                os.environ["MAGE_FLOW_OPT_C"] = "1"
                c1 = model(**kw, packed_layout=layout)
            finally:
                os.environ["MAGE_FLOW_OPT_B"] = "0"
                os.environ["MAGE_FLOW_OPT_C"] = "0"
            cm = error(c0, c1)
            print("smoke C", il, tl, cm, flush=True)
            assert cm["finite"], "Nonfinite packed QKV result"
            if not cm["exact"]:
                print("Warning: GEMM shape changed rounding; full benchmark is diagnostic only.")
        if opt_d:
            os.environ["MAGE_FLOW_OPT_B"] = "1"
            try:
                d0 = model(**kw, packed_layout=layout)
                os.environ["MAGE_FLOW_OPT_D"] = "1"
                d1 = model(**kw, packed_layout=layout)
            finally:
                os.environ["MAGE_FLOW_OPT_B"] = "0"
                os.environ["MAGE_FLOW_OPT_D"] = "0"
            dm = error(d0, d1)
            print("smoke D", il, tl, dm, flush=True)
            assert dm["finite"] and dm["exact"], "Non-exact SDPA metadata result"
        metrics = error(a, b)
        print("smoke", il, tl, metrics, flush=True)
        assert metrics["finite"] and metrics["exact"], "Non-exact smoke result"


@torch.no_grad()
def benchmark(args):
    pipe = MageFlowPipeline.from_pretrained(args.model, device="cuda", attn_type=args.backend)
    transformer = pipe.model.transformer
    if args.opt_c:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        transformer.prepare_packed_qkv()
        torch.cuda.synchronize()
        print("packed QKV setup ms:", (time.perf_counter()-t0)*1000,
              "resident delta MiB:", (torch.cuda.memory_allocated()-before)/2**20, flush=True)
    prompts = ["A mountain lake reflecting a clear blue sky"]
    heights, widths = [args.size], [args.size]
    if args.mixed:
        prompts.append("A red ceramic vase on a wooden table")
        heights.append(args.size // 2)
        widths.append(args.size)
    kw = dict(steps=args.steps, cfg=args.cfg, heights=heights, widths=widths,
              seeds=list(range(42, 42 + len(prompts))), batch_cfg=not args.separate_cfg)

    def run(mode, capture=False):
        os.environ["MAGE_FLOW_OPT_A"] = "1" if args.opt_b or args.opt_c or args.opt_d else str(mode)
        os.environ["MAGE_FLOW_OPT_B"] = "1" if args.opt_c or args.opt_d else str(mode) if args.opt_b or args.opt_ab or args.opt_abd else "0"
        os.environ["MAGE_FLOW_OPT_C"] = str(mode) if args.opt_c else "0"
        os.environ["MAGE_FLOW_OPT_D"] = str(mode) if args.opt_d or args.opt_abd else "0"
        events, outputs = [], []

        def pre(_m, _inp):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            events.append((start, end))

        def post(_m, _inp, out):
            events[-1][1].record()
            if capture:
                outputs.append(out.detach().cpu())

        h1 = transformer.register_forward_pre_hook(pre)
        h2 = transformer.register_forward_hook(post)
        try:
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            images = pipe.generate(prompts, **kw)
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - t0)
            peak = torch.cuda.max_memory_allocated()
            assert events, "No transformer calls observed"
            dit = sum(s.elapsed_time(e) for s, e in events)
            return (elapsed, dit, peak / 2**20, (peak-before) / 2**20), images, outputs
        finally:
            h1.remove()
            h2.remove()

    for mode in (0, 1):
        for _ in range(args.warmup):
            run(mode)
    results = {0: [], 1: []}
    for i in range(args.repeats):
        for mode in ((0, 1) if i % 2 == 0 else (1, 0)):
            m, _, _ = run(mode)
            results[mode].append(m)
            print(f"mode={mode} end_to_end_ms={m[0]:.3f} dit_ms={m[1]:.3f} "
                  f"peak_MiB={m[2]:.1f} delta_MiB={m[3]:.1f}", flush=True)
    med = {k: [statistics.median(col) for col in zip(*v)] for k, v in results.items()}
    print("median [end_to_end_ms, dit_ms, peak_MiB, delta_MiB]", med)
    print("speedup end-to-end/DiT:", med[0][0]/med[1][0], med[0][1]/med[1][1])

    _, images_a, states_a = run(0, capture=True)
    _, images_b, states_b = run(1, capture=True)
    assert len(states_a) == len(states_b)
    exact = True
    for i, (a, b) in enumerate(zip(states_a, states_b)):
        metrics = error(a, b)
        exact = exact and metrics["exact"] and metrics["finite"]
        print("denoise transformer call", i, metrics)
    assert len(images_a) == len(images_b) == len(prompts)
    for i, (a, b) in enumerate(zip(images_a, images_b)):
        aa = np.asarray(a).astype(np.float64)
        bb = np.asarray(b).astype(np.float64)
        exact = exact and bool(np.array_equal(aa, bb))
        mse = np.mean((aa - bb) ** 2)
        print("image", i, "exact", bool(np.array_equal(aa, bb)),
              "mae", np.abs(aa-bb).mean(), "psnr", float("inf") if mse == 0 else
              10 * np.log10(255**2 / mse))

    if args.opt_abd:
        assert exact, "Cumulative A+B+D comparison is not bitwise exact"

    if args.profile_stages:
        # Separately synchronize stage boundaries for diagnostic wall times.
        # This is NOT the uninstrumented latency benchmark above; all original
        # pipeline calls (including mandatory content screening) still execute.
        from contextlib import ExitStack
        from unittest.mock import patch
        from collections import defaultdict
        import mage_flow.pipeline as pipeline

        durations = defaultdict(list)

        def wrapper(original, label):
            def call(*a, **kw):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                try:
                    return original(*a, **kw)
                finally:
                    torch.cuda.synchronize()
                    durations[label].append(1000 * (time.perf_counter() - t0))
            return call

        stages = {
            "get_noise": "noise generation",
            "encode_noise": "watermark noise encoding",
            "_encode_texts_packed": "prompt encoding",
            "_build_pack_ctx": "packing setup",
            "_velocity": "denoising forward",
            "_decode_one": "VAE decode and image conversion",
        }
        with ExitStack() as stack:
            for attr, label in stages.items():
                stack.enter_context(patch.object(pipeline, attr,
                    wrapper(getattr(pipeline, attr), label)))
            enc = pipe.model.txt_enc
            stack.enter_context(patch.object(enc, "screen_text",
                wrapper(enc.screen_text, "content screening")))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pipe.generate(prompts, **kw)
            torch.cuda.synchronize()
            total = 1000 * (time.perf_counter() - t0)
        print("stage profile (synchronized diagnostic, ms):")
        for label, vals in durations.items():
            print(f"  {label}: {sum(vals):.3f} ({len(vals)} calls)")
        other = total - sum(sum(v) for v in durations.values())
        print(f"  other pipeline work + boundaries: {other:.3f}")
        print(f"  diagnostic total: {total:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="HF checkpoint or local directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--opt-b", action="store_true", help="Compare A vs A+B (fused BF16 pointwise)")
    group.add_argument("--opt-c", action="store_true", help="Compare A+B vs A+B+C (packed QKV)")
    group.add_argument("--opt-ab", action="store_true", help="Compare original vs A+B directly")
    group.add_argument("--opt-abd", action="store_true", help="Compare original vs A+B+D directly (SDPA only)")
    group.add_argument("--opt-d", action="store_true", help="Compare A+B vs A+B+D (cached SDPA host boundaries)")
    parser.add_argument("--profile-stages", action="store_true", help="Additional synchronized pipeline stage timing")
    parser.add_argument("--backend", choices=["flash2", "sdpa", "flash4"], default="flash2")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--separate-cfg", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "Run on the SCC GPU node"
    assert args.repeats > 0 and args.warmup >= 0
    print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    print("attention backend:", args.backend)
    set_attn_backend(args.backend)
    if (args.opt_d or args.opt_abd) and args.backend != "sdpa":
        parser.error("--opt-d and --opt-abd are specific to the SDPA backend")
    print("comparison:", "original vs A+B+D" if args.opt_abd else "A+B vs A+B+D" if args.opt_d else "A+B vs A+B+C" if args.opt_c else "A vs A+B" if args.opt_b else "original vs A+B" if args.opt_ab else "baseline vs A")
    smoke(args.opt_b or args.opt_ab or args.opt_abd, args.opt_c, args.opt_d or args.opt_abd)
    if args.model:
        benchmark(args)
