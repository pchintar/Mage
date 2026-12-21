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
def smoke(opt_b=False):
    os.environ['MAGE_FLOW_OPT_B'] = '0'
    torch.manual_seed(42)
    params = MageFlowParams(in_channels=128, out_channels=128, context_in_dim=256,
                            hidden_size=128, num_heads=2, depth=2,
                            axes_dim=[16, 24, 24], checkpoint=False)
    model = MageFlow(params).cuda().bfloat16().eval()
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
        metrics = error(a, b)
        print("smoke", il, tl, metrics, flush=True)
        assert metrics["finite"] and metrics["exact"], "Non-exact smoke result"


@torch.no_grad()
def benchmark(args):
    pipe = MageFlowPipeline.from_pretrained(args.model, device="cuda", attn_type=args.backend)
    transformer = pipe.model.transformer
    screening_test = args.opt_screen or args.opt_ab_screen
    nonstatic_screen = args.dynamic_screen or args.regional_screen or args.fa2_sync
    if screening_test:
        from contextlib import contextmanager, ExitStack
        from unittest.mock import patch
        from transformers import CompileConfig
        from mage_flow.profile_screening import checked
        enc = pipe.model.txt_enc
        hf = enc.hf_module
        expected_impl = {"flash2": "flash_attention_2", "sdpa": "sdpa"}[args.backend]
        assert hf.config.text_config._attn_implementation == expected_impl, (
            "Unexpected Qwen text backend; unset VF_HF_ATTN_IMPL")
        # Transformers 5.5 explicitly requires graph breaks for FA2 + StaticCache.
        compile_config = CompileConfig(fullgraph=args.backend != "flash2", dynamic=False,
                                       backend="inductor", mode=None,
                                       options={"triton.cudagraphs": False})
        compile_screen = True
        print("Screening backend:", expected_impl, "cache:",
              "original DynamicCache" if nonstatic_screen else "StaticCache",
              "fullgraph:", True if args.regional_screen else compile_config.fullgraph, flush=True)
        original_screen = enc.screen_text
        original_generate = hf.generate
        baseline_verdicts = {}
        baseline_tokens = {}
        compile_requests = [0]
        sync_skips = [0]
        cache_appends, cache_grows = [0], [0]
        if args.fa2_cache:
            from transformers.cache_utils import DynamicLayer
            original_cache_update = DynamicLayer.update
            print("FA2 cache experiment: 32-token amortized capacity; exact logical-prefix views", flush=True)
        if args.fa2_sync:
            from transformers import modeling_flash_attention_utils as flash_utils
            original_packed_check = flash_utils._is_packed_sequence
            print("FA2 sync experiment: exact single-position packed-check simplification; no compilation", flush=True)
        original_get_compiled = hf.get_compiled_call
        if args.dynamic_screen:
            from functools import wraps
            from transformers.cache_utils import DynamicCache
            original_forward = hf.forward
            # Compile only single-token decode. Prefill, cache creation/update,
            # generation loop, stopping criteria and FA2 remain unchanged.
            compiled_decode = torch.compile(
                original_forward, backend="inductor", fullgraph=False, dynamic=True,
                options={"triton.cudagraphs": False})

            @wraps(original_forward)
            def decode_forward(*a, **kw):
                ids = kw.get("input_ids", a[0] if a else None)
                if isinstance(ids, torch.Tensor) and ids.shape[-1] == 1:
                    assert isinstance(kw.get("past_key_values"), DynamicCache), (
                        "Expected original DynamicCache during FA2 decoding")
                    compile_requests[0] += 1
                    return compiled_decode(*a, **kw)
                return original_forward(*a, **kw)

        if args.unmark_cache_addresses:
            from transformers.cache_utils import StaticLayer
            original_cache_init = StaticLayer.lazy_initialization
            suppressed_marks = [0]
            initialized_layers = []

            def no_static_address(tensor, *a, **kw):
                # Inductor without CUDA graphs needs fixed shapes, not fixed pointers.
                # Only suppress marks made during this StaticLayer initialization.
                suppressed_marks[0] += 1

            def initialize_cache(layer, *a, **kw):
                with patch.object(torch._dynamo, "mark_static_address", no_static_address):
                    result = original_cache_init(layer, *a, **kw)
                if args.release_cache_storage:
                    initialized_layers.append(layer)
                return result

        if args.regional_screen:
            import functools
            from transformers.cache_utils import DynamicCache
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer
            layers = [m for m in hf.modules() if isinstance(m, Qwen3VLTextDecoderLayer)]
            assert layers, "No Qwen3-VL text decoder layers found"

            # Exactly the upstream post-attention residual + normalized MLP
            # sequence. Pass only modules/tensors needed by this region: no
            # layer_idx, cache, positions or attention masks enter Dynamo.
            def tail(norm, mlp, residual, attn_output):
                hidden = residual + attn_output
                return hidden + mlp(norm(hidden))

            compiled_tail = torch.compile(tail, backend="inductor", fullgraph=True,
                                          dynamic=False, options={"triton.cudagraphs": False})

            def regional_forward(layer, original):
                @functools.wraps(original)
                def call(hidden_states, position_embeddings, attention_mask=None,
                         position_ids=None, past_key_values=None, use_cache=False, **kw):
                    if hidden_states.shape[1] != 1:
                        return original(hidden_states, position_embeddings,
                                        attention_mask=attention_mask, position_ids=position_ids,
                                        past_key_values=past_key_values, use_cache=use_cache, **kw)
                    assert isinstance(past_key_values, DynamicCache), "Expected original DynamicCache"
                    # Upstream Qwen3VLTextDecoderLayer.forward, through attention.
                    residual = hidden_states
                    attn_output, _ = layer.self_attn(
                        hidden_states=layer.input_layernorm(hidden_states),
                        attention_mask=attention_mask, position_ids=position_ids,
                        past_key_values=past_key_values, use_cache=use_cache,
                        position_embeddings=position_embeddings, **kw)
                    compile_requests[0] += 1
                    return compiled_tail(layer.post_attention_layernorm, layer.mlp,
                                         residual, attn_output)
                return call

            regional_wrappers = [(layer, regional_forward(layer, layer.forward)) for layer in layers]
            print("Regional compilation: decode-only post-attention tail in", len(layers),
                  "layers; FA2 and DynamicCache remain eager", flush=True)

        def get_compiled(*a, **kw):
            compile_requests[0] += 1
            return original_get_compiled(*a, **kw)

        @contextmanager
        def screen_context(mode, capture):
            def screened(prompt, *a, **kw):
                had_cache = hasattr(hf, "_cache")
                previous_cache = getattr(hf, "_cache", None)
                tokens = None
                before = torch.cuda.memory_allocated()
                if mode and args.release_cache_storage:
                    initialized_layers.clear()

                def generate(*ga, **gkw):
                    nonlocal tokens
                    if mode and not nonstatic_screen:
                        gkw.update(cache_implementation="static", disable_compile=not compile_screen,
                                   compile_config=compile_config if compile_screen else None)
                    out = original_generate(*ga, **gkw)
                    if capture:
                        seq = out if isinstance(out, torch.Tensor) else out.sequences
                        tokens = seq.detach().cpu()
                    return out

                try:
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(hf, "generate", generate))
                        if mode and args.dynamic_screen:
                            stack.enter_context(patch.object(hf, "forward", decode_forward))
                        elif mode and args.regional_screen:
                            for layer, wrapper in regional_wrappers:
                                stack.enter_context(patch.object(layer, "forward", wrapper))
                        elif args.fa2_sync and (mode or (args.fa2_cache and args.opt_screen)):
                            def packed_check(position_ids, batch_size):
                                # For a 1x1 integer tensor p, arange(1)+min(p)-p
                                # is exactly zero. HF's packed predicate is false.
                                # Every other shape/dtype uses the original path.
                                if (isinstance(position_ids, torch.Tensor)
                                        and position_ids.shape == (1, 1)
                                        and position_ids.dtype == torch.int64
                                        and batch_size == 1):
                                    if capture:
                                        assert not bool(original_packed_check(position_ids, batch_size))
                                    sync_skips[0] += 1
                                    return False
                                return original_packed_check(position_ids, batch_size)
                            stack.enter_context(patch.object(flash_utils, "_is_packed_sequence", packed_check))
                        elif not nonstatic_screen:
                            stack.enter_context(patch.object(hf, "get_compiled_call", get_compiled))
                        if mode and args.unmark_cache_addresses:
                            stack.enter_context(patch.object(StaticLayer, "lazy_initialization", initialize_cache))
                        if mode and args.fa2_cache:
                            def cache_update(layer, key_states, value_states, *ca, **ck):
                                # Only normal single-token greedy decode. Prefill and
                                # any other cache type/shape use HF's original update.
                                if (type(layer) is not DynamicLayer or not layer.is_initialized
                                        or key_states.ndim != 4 or key_states.shape[0] != 1
                                        or key_states.shape[-2] != 1 or layer.keys.numel() == 0
                                        or layer.keys.shape[:-2] != key_states.shape[:-2]
                                        or layer.keys.shape[-1] != key_states.shape[-1]
                                        or layer.values.shape[:-2] != value_states.shape[:-2]
                                        or layer.values.shape[-1] != value_states.shape[-1]):
                                    return original_cache_update(layer, key_states, value_states, *ca, **ck)
                                old_k, old_v = layer.keys, layer.values
                                n = old_k.shape[-2]
                                if capture:
                                    ref_k = torch.cat((old_k, key_states), dim=-2)
                                    ref_v = torch.cat((old_v, value_states), dim=-2)
                                # Retain backing storage on the request-local layer;
                                # the externally visible sequence length is always n+1.
                                kb = getattr(layer, "_mage_key_buffer", None)
                                vb = getattr(layer, "_mage_value_buffer", None)
                                if (kb is None or vb is None or kb.shape[-2] < n + 1
                                        or old_k.data_ptr() != kb.data_ptr()
                                        or old_v.data_ptr() != vb.data_ptr()):
                                    kb = old_k.new_empty((*old_k.shape[:-2], n + 32, old_k.shape[-1]))
                                    vb = old_v.new_empty((*old_v.shape[:-2], n + 32, old_v.shape[-1]))
                                    kb[..., :n, :].copy_(old_k)
                                    vb[..., :n, :].copy_(old_v)
                                    layer._mage_key_buffer, layer._mage_value_buffer = kb, vb
                                    cache_grows[0] += 1
                                kb[..., n:n+1, :].copy_(key_states)
                                vb[..., n:n+1, :].copy_(value_states)
                                layer.keys, layer.values = kb[..., :n+1, :], vb[..., :n+1, :]
                                cache_appends[0] += 1
                                if capture:
                                    assert torch.equal(layer.keys, ref_k) and torch.equal(layer.values, ref_v), (
                                        "Cache valid-prefix differs from original concatenation")
                                return layer.keys, layer.values
                            stack.enter_context(patch.object(DynamicLayer, "update", cache_update))
                        verdict = original_screen(prompt, *a, **kw)
                    signature = checked(verdict)
                    if not mode:
                        baseline_verdicts.setdefault(prompt, signature)
                        if capture:
                            baseline_tokens[prompt] = tokens
                    assert signature == baseline_verdicts[prompt], "Screening verdict changed"
                    if mode and capture:
                        assert tokens is not None and baseline_tokens[prompt] is not None
                        assert torch.equal(tokens, baseline_tokens[prompt]), "Screening tokens changed"
                    return verdict
                finally:
                    if mode and args.release_cache_storage:
                        # Only layers freshly initialized for this call are tracked.
                        # Drop Python references, never resize storage or mutate its data.
                        from weakref import ref
                        tracked = []
                        for layer in initialized_layers:
                            for name in ("keys", "values"):
                                tensor = getattr(layer, name, None)
                                if isinstance(tensor, torch.Tensor):
                                    if capture:
                                        tracked.append(ref(tensor))
                                    setattr(layer, name, None)
                                del tensor
                        initialized_layers.clear()
                        if capture:
                            print("request cache tensor references still alive:",
                                  sum(w() is not None for w in tracked), "/", len(tracked), flush=True)
                    if mode:
                        # Release the experimental request cache before DiT/VAE.
                        if had_cache:
                            hf._cache = previous_cache
                        elif hasattr(hf, "_cache"):
                            del hf._cache
                    if capture:
                        print("screening mode", mode, "cache released; allocated delta MiB:",
                              (torch.cuda.memory_allocated()-before)/2**20, flush=True)

            with patch.object(enc, "screen_text", screened):
                yield
    prompts = ["A mountain lake reflecting a clear blue sky"]
    heights, widths = [args.size], [args.size]
    if args.mixed:
        prompts.append("A red ceramic vase on a wooden table")
        heights.append(args.size // 2)
        widths.append(args.size)
    kw = dict(steps=args.steps, cfg=args.cfg, heights=heights, widths=widths,
              seeds=list(range(42, 42 + len(prompts))), batch_cfg=not args.separate_cfg)

    def run(mode, capture=False):
        os.environ["MAGE_FLOW_OPT_A"] = "1" if args.opt_b or args.opt_screen else str(mode)
        os.environ["MAGE_FLOW_OPT_B"] = "1" if args.opt_screen else str(mode) if args.opt_b or args.opt_ab or args.opt_ab_screen else "0"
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
            if screening_test:
                with screen_context(mode, capture):
                    images = pipe.generate(prompts, **kw)
            else:
                images = pipe.generate(prompts, **kw)
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - t0)
            peak = torch.cuda.max_memory_allocated()
            assert events, "No transformer calls observed"
            dit = sum(s.elapsed_time(e) for s, e in events)
            metrics = (elapsed, dit, peak / 2**20, (peak-before) / 2**20)
            if screening_test:
                metrics += (torch.cuda.max_memory_reserved() / 2**20,)
            return metrics, images, outputs
        finally:
            h1.remove()
            h2.remove()

    results = {0: [], 1: []}

    def record(mode):
        m, _, _ = run(mode)
        results[mode].append(m)
        extra = f" reserved_peak_MiB={m[4]:.1f}" if screening_test else ""
        print(f"mode={mode} end_to_end_ms={m[0]:.3f} dit_ms={m[1]:.3f} "
              f"peak_MiB={m[2]:.1f} delta_MiB={m[3]:.1f}" + extra, flush=True)

    if screening_test:
        # Baseline first so compiled static cache and allocator do not contaminate
        # its memory measurements. Cold correctness/compile run is not timed.
        _, images_a, states_a = run(0, capture=True)
        for _ in range(args.warmup):
            run(0)
        for _ in range(args.repeats):
            record(0)
        if args.backend == "flash2" and not nonstatic_screen:
            print("Checking eager FA2 static-cache correctness before compilation", flush=True)
            compile_screen = False
            try:
                _, probe_images, probe_states = run(1, capture=True)
                assert len(probe_states) == len(states_a)
                assert all(torch.equal(a, b) for a, b in zip(states_a, probe_states))
                assert len(probe_images) == len(images_a)
                assert all(np.array_equal(np.asarray(a), np.asarray(b))
                           for a, b in zip(images_a, probe_images))
                print("Eager FA2 static-cache correctness passed", flush=True)
            finally:
                compile_screen = True
        from torch._dynamo.utils import counters
        graphs_before = counters["stats"]["unique_graphs"]
        print("Starting FA2 correctness run" if args.fa2_sync else
              "Starting compiled screening correctness/compile run", flush=True)
        t0 = time.perf_counter()
        skips_before = sync_skips[0]
        run(1, capture=True)
        if args.fa2_sync:
            print("Single-position predicates verified and skipped:", sync_skips[0]-skips_before, flush=True)
            if args.fa2_cache:
                print("Cache appends verified:", cache_appends[0], "buffer growths:", cache_grows[0], flush=True)
                assert cache_appends[0] > 0, "No eligible cache updates observed"
            assert sync_skips[0] > 0, "No eligible FA2 checks observed"
        else:
            print("cold validation run ms:", (time.perf_counter()-t0)*1000,
                  "compiled call requests:", compile_requests[0], flush=True)
            assert compile_requests[0] > 0, "No compiled decoding calls observed"
            assert counters["stats"]["unique_graphs"] > graphs_before, "No new Dynamo graphs observed"
        for _ in range(args.warmup):
            run(1)
        warmed_graphs = counters["stats"]["unique_graphs"]
        for _ in range(args.repeats):
            record(1)
        if args.dynamic_screen or args.regional_screen:
            extra_graphs = counters["stats"]["unique_graphs"] - warmed_graphs
            print("New Dynamo graphs during timed candidate runs:", extra_graphs, flush=True)
            assert extra_graphs == 0, "Candidate still recompiling during timing; not a steady-state result"
        _, images_b, states_b = run(1, capture=True)
        print("screening token and verdict equality: True", flush=True)
        print("peak allocated delta MiB:",
              max(m[2] for m in results[1])-max(m[2] for m in results[0]),
              "peak reserved delta MiB:",
              max(m[4] for m in results[1])-max(m[4] for m in results[0]), flush=True)
        print("Dynamo graph stats:", dict(counters["stats"]), flush=True)
        if args.backend == "flash2":
            print("Dynamo graph breaks:", sum(counters["graph_break"].values()),
                  "unique reasons:", len(counters["graph_break"]), flush=True)
        if args.unmark_cache_addresses:
            print("Suppressed cache-only static-address marks:", suppressed_marks[0], flush=True)
    else:
        for mode in (0, 1):
            for _ in range(args.warmup):
                run(mode)
        for i in range(args.repeats):
            for mode in ((0, 1) if i % 2 == 0 else (1, 0)):
                record(mode)
        _, images_a, states_a = run(0, capture=True)
        _, images_b, states_b = run(1, capture=True)
    med = {k: [statistics.median(col) for col in zip(*v)] for k, v in results.items()}
    print("median [end_to_end_ms, dit_ms, peak_MiB, delta_MiB" +
          (", reserved_peak_MiB]" if screening_test else "]"), med)
    print("speedup end-to-end/DiT:", med[0][0]/med[1][0], med[0][1]/med[1][1])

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

    if args.opt_ab or screening_test:
        assert exact, "Optimized comparison is not bitwise exact"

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
    group.add_argument("--opt-ab", action="store_true", help="Compare original vs A+B directly")
    group.add_argument("--opt-screen", action="store_true", help="Compare A+B vs A+B + experimental compiled screening")
    group.add_argument("--opt-ab-screen", action="store_true", help="Compare original vs A+B + experimental compiled screening")
    screen_compile_group = parser.add_mutually_exclusive_group()
    screen_compile_group.add_argument("--dynamic-screen", action="store_true", help="Compile only single-token FA2 decode, keeping the original DynamicCache")
    screen_compile_group.add_argument("--regional-screen", action="store_true", help="Compile only single-token post-attention MLP/residual region, preserving original FA2 and DynamicCache")
    screen_compile_group.add_argument("--fa2-sync", action="store_true", help="Eliminate only redundant 1x1 integer packed-position checks during FA2 screening")
    parser.add_argument("--fa2-cache", action="store_true", help="With --fa2-sync, amortize DynamicCache append; --opt-screen isolates cache gain over A+B+sync")
    parser.add_argument("--profile-stages", action="store_true", help="Additional synchronized pipeline stage timing")
    parser.add_argument("--unmark-cache-addresses", action="store_true", help="Experimental request-local cache allocation without Dynamo static-address pinning")
    parser.add_argument("--release-cache-storage", action="store_true", help="Drop freshly initialized request cache tensor references after screening")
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
    if args.fa2_cache and not args.fa2_sync:
        parser.error("--fa2-cache requires --fa2-sync")
    if (args.dynamic_screen or args.regional_screen or args.fa2_sync) and not ((args.opt_screen or args.opt_ab_screen) and args.backend == "flash2" and args.model):
        parser.error("This screening experiment requires an FA2 screening comparison and --model")
    if (args.dynamic_screen or args.regional_screen or args.fa2_sync) and (args.unmark_cache_addresses or args.release_cache_storage):
        parser.error("DynamicCache must not use static-cache cleanup options")
    if args.release_cache_storage and not args.unmark_cache_addresses:
        parser.error("--release-cache-storage requires --unmark-cache-addresses")
    if args.unmark_cache_addresses and not (args.opt_screen or args.opt_ab_screen):
        parser.error("--unmark-cache-addresses requires a compiled screening comparison")
    if (args.opt_screen or args.opt_ab_screen) and (args.backend not in ("sdpa", "flash2") or args.profile_stages):
        parser.error("Compiled screening requires SDPA or FA2 and no stage profiling")
    print("comparison:", "A+B+FA2 sync vs A+B+FA2 sync+cache" if args.opt_screen and args.fa2_cache else
          "A+B vs A+B+screening" if args.opt_screen else
          "original vs A+B+screening" if args.opt_ab_screen else
          "A vs A+B" if args.opt_b else "original vs A+B" if args.opt_ab else "baseline vs A")
    smoke(args.opt_b or args.opt_ab or args.opt_screen or args.opt_ab_screen)
    if args.model:
        benchmark(args)
