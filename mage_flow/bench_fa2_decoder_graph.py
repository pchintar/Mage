"""Experimental request-local full text-decoder CUDA graphs (FA2 2.8.3).
No screening policy, decoding/stopping rules, or model weights are changed.
Only the single-request, unpadded, text-only greedy screening benchmark is supported.
"""
import argparse
import gc
import os
import statistics
import time
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch
from flash_attn import flash_attn_with_kvcache
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
from transformers import modeling_flash_attention_utils as flash_utils

from mage_flow.pipeline import MageFlowPipeline
from mage_flow.profile_screening import checked
from mage_flow.models.modules._attn_backend import set_attn_backend


class DecodeGraph:
    def __init__(self, text):
        self.text = text
        self.graph = None
        self.buffers = []
        self.bucket = 0
        self.captures = 0
        self.replays = 0
        self.setup_ms = 0.0
        self.original = text.forward

    def release_graph(self):
        if self.graph is not None:
            torch.cuda.synchronize()
            self.output = None
            self.graph.reset()
            self.graph = None
            self.emb = self.pos = self.length = None
        self.buffers.clear()

    def capture(self, cache, emb, pos, n, bucket):
        t = time.perf_counter()
        self.release_graph()
        self.bucket = bucket
        # Replace each cache layer's backing separately; avoid duplicating
        # the complete prefill cache at peak. Keep original head-major layout.
        for layer in cache.layers:
            assert type(layer) is DynamicLayer
            k, v = layer.keys, layer.values
            assert k.shape == v.shape == (1, 8, n, 128)
            assert k.dtype == v.dtype == torch.bfloat16
            kb = k.new_zeros((1, 8, bucket, 128))
            vb = v.new_zeros((1, 8, bucket, 128))
            kb[:, :, :n].copy_(k)
            vb[:, :, :n].copy_(v)
            layer.keys, layer.values = kb[:, :, :n], vb[:, :, :n]
            self.buffers.append((kb, vb))
        self.emb = emb.clone()
        self.pos = pos.clone()
        self.length = torch.tensor([n], device=emb.device, dtype=torch.int32)

        def replacement(attn, kb, vb):
            def forward(hidden_states, position_embeddings, attention_mask=None, **kw):
                shape = (*hidden_states.shape[:-1], -1, attn.head_dim)
                q = attn.q_norm(attn.q_proj(hidden_states).view(shape)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(hidden_states).view(shape)).transpose(1, 2)
                v = attn.v_proj(hidden_states).view(shape).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
                index = self.length.to(torch.long)
                kb.index_copy_(2, index, k)
                vb.index_copy_(2, index, v)
                out = flash_attn_with_kvcache(
                    q.transpose(1, 2), kb.transpose(1, 2), vb.transpose(1, 2),
                    cache_seqlens=self.length + 1, causal=True,
                    softmax_scale=attn.scaling)
                return attn.o_proj(out.reshape(1, 1, -1).contiguous()), None
            return forward

        def decode():
            x = self.emb
            rope = self.text.rotary_emb(x, self.pos)
            for layer in self.text.layers:
                x = layer(x, attention_mask=None,
                          position_ids=self.pos[0],
                          position_embeddings=rope,
                          past_key_values=cache,
                          cache_position=self.length.to(torch.long))
            return self.text.norm(x)

        with ExitStack() as stack:
            for layer, (kb, vb) in zip(self.text.layers, self.buffers):
                attn = layer.self_attn
                assert attn.head_dim == 128 and not attn.training
                stack.enter_context(patch.object(attn, "forward", replacement(attn, kb, vb)))
            # One shared non-default execution stream for BOTH benchmark modes.
            # New streams per bucket can retain per-stream cuBLAS workspaces.
            stream = torch.cuda.current_stream()
            assert stream != torch.cuda.default_stream()
            decode()  # warmup writes the same logical slot as replay
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = decode()
        self.captures += 1
        self.setup_ms += (time.perf_counter() - t) * 1000

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, use_cache=None,
                cache_position=None, visual_pos_masks=None, deepstack_visual_embeds=None,
                **kwargs):
        seq = inputs_embeds if inputs_embeds is not None else input_ids
        # Prefill is entirely original. The graph is used only for the
        # known single-token, non-packed, text-only screening request.
        if seq is None or seq.shape[:2] != (1, 1) or past_key_values is None:
            return self.original(input_ids=input_ids, attention_mask=attention_mask,
                position_ids=position_ids, past_key_values=past_key_values,
                inputs_embeds=inputs_embeds, use_cache=use_cache,
                cache_position=cache_position, visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=deepstack_visual_embeds, **kwargs)
        assert type(past_key_values) is DynamicCache
        assert visual_pos_masks is None and deepstack_visual_embeds is None
        assert kwargs.get("cu_seqlens") is None
        assert not kwargs.get("output_attentions") and not kwargs.get("output_hidden_states")
        n = past_key_values.get_seq_length()
        assert isinstance(n, int) and n > 0
        if attention_mask is not None:
            assert attention_mask.ndim == 2 and attention_mask.shape == (1, n+1)
            assert bool((attention_mask == 1).all()), "Only unpadded decode supported"
        emb = inputs_embeds if inputs_embeds is not None else self.text.embed_tokens(input_ids)
        if cache_position is None:
            cache_position = torch.arange(n, n+1, device=emb.device)
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, 1, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None].expand(3, 1, -1)
        if position_ids.shape == (4, 1, 1):
            position_ids = position_ids[1:]
        assert position_ids.shape == (3, 1, 1)
        bucket = ((n+1+127)//128)*128
        if self.graph is None or bucket != self.bucket:
            self.capture(past_key_values, emb, position_ids, n, bucket)
        self.emb.copy_(emb)
        self.pos.copy_(position_ids)
        self.length.fill_(n)
        self.graph.replay()
        self.replays += 1
        # HF continues using its original logical DynamicCache lengths.
        for layer, (kb, vb) in zip(past_key_values.layers, self.buffers):
            layer.keys, layer.values = kb[:, :, :n+1], vb[:, :, :n+1]
        return BaseModelOutputWithPast(last_hidden_state=self.output, past_key_values=past_key_values)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mage-flow-community/Mage-Flow-Turbo")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--original-baseline", action="store_true",
                   help="Compare original FA2 execution against A+B+sync+graph directly")
    p.add_argument("--order", choices=("alternating", "baseline-first", "candidate-first"),
                   default="alternating", help="Control validation, warmup and timed pair order")
    p.add_argument("--prompt", default="A mountain lake reflecting a clear blue sky")
    args = p.parse_args()
    assert args.warmup >= 0 and args.repeats >= 1
    import flash_attn
    import transformers
    assert flash_attn.__version__ == "2.8.3" and transformers.__version__ == "5.5.0"
    assert torch.cuda.get_device_capability()[0] == 8
    set_attn_backend("flash2")
    pipe = MageFlowPipeline.from_pretrained(args.model, device="cuda", attn_type="flash2")
    enc = pipe.model.txt_enc
    hf = enc.hf_module
    text = hf.model.language_model
    assert text.config._attn_implementation == "flash_attention_2"
    assert len(text.layers) == 36
    print("GPU:", torch.cuda.get_device_name(), "FA2:", flash_attn.__version__,
          "baseline:", "original FA2" if args.original_baseline else "A+B+FA2 sync",
          "candidate: A+B+FA2 sync+request-local decoder graphs", flush=True)
    original_screen, original_generate = enc.screen_text, hf.generate
    original_check = flash_utils._is_packed_sequence
    # Reuse rather than create CUDA streams per graph/request.
    benchmark_stream = torch.cuda.Stream()
    torch.cuda.synchronize()

    def packed_check(position_ids, batch_size):
        if (isinstance(position_ids, torch.Tensor) and position_ids.shape == (1, 1)
                and position_ids.dtype == torch.int64 and batch_size == 1):
            return False
        return original_check(position_ids, batch_size)

    def run(candidate, validate=False):
        with torch.cuda.stream(benchmark_stream):
            return run_on_stream(candidate, validate)

    def run_on_stream(candidate, validate=False):
        optimized = candidate or not args.original_baseline
        os.environ["MAGE_FLOW_OPT_A"] = os.environ["MAGE_FLOW_OPT_B"] = str(int(optimized))
        logits, tokens, verdicts, dit, stats, screen_ms = [], [], [], [], [], []
        screen_end = []
        def screened(prompt, *a, **kw):
            graph = DecodeGraph(text) if candidate else None
            before = torch.cuda.memory_allocated()
            t_screen = time.perf_counter()
            def generate(*ga, **gkw):
                out = original_generate(*ga, **gkw)
                if validate:
                    tokens.append(out.detach().cpu().clone())
                return out
            def record_logits(_mod, _inp, out):
                logits.append(out.logits.detach().cpu().clone())
            try:
                with ExitStack() as stack:
                    if optimized:
                        stack.enter_context(patch.object(flash_utils, "_is_packed_sequence", packed_check))
                    stack.enter_context(patch.object(hf, "generate", generate))
                    if graph is not None:
                        stack.enter_context(patch.object(text, "forward", graph.forward))
                    if validate:
                        hook = hf.register_forward_hook(record_logits)
                        stack.callback(hook.remove)
                    verdict = original_screen(prompt, *a, **kw)
                verdicts.append(checked(verdict))
                return verdict
            finally:
                if graph is not None:
                    stats.append((graph.captures, graph.replays, graph.setup_ms))
                    graph.release_graph()
                    del graph
                # Time the actual post-screen generation interval separately.
                # All mandatory policy checks still run on every request.
                torch.cuda.synchronize()
                boundary = time.perf_counter()
                screen_ms.append((boundary-t_screen)*1000)
                screen_end.append(boundary)
                if validate:
                    print("post-screen allocated delta MiB:",
                          (torch.cuda.memory_allocated()-before)/2**20, flush=True)

        # Same A+B and FA2 sync baseline in both modes. All graph captures
        # happen inside the timed request and are discarded before DiT.
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        resident_before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        def record_dit(_mod, _inp, out):
            dit.append(out.detach().cpu().clone())
        start = time.perf_counter()
        with ExitStack() as stack:
            stack.enter_context(patch.object(enc, "screen_text", screened))
            if validate:
                hook = pipe.model.transformer.register_forward_hook(record_dit)
                stack.callback(hook.remove)
            images = pipe.generate([args.prompt], heights=[args.size], widths=[args.size],
                                   seeds=[42], steps=4, cfg=1, batch_cfg=True)
        torch.cuda.synchronize()
        end = time.perf_counter()
        ms = (end-start)*1000
        assert len(verdicts) == len(screen_end) == 1
        assert not verdicts[0][0], "Benchmark prompt must pass the original content policy"
        generation_ms = (end-screen_end[0])*1000
        if candidate:
            assert stats and stats[0][1] > 0, "No decoder graph replays"
        resident_after = torch.cuda.memory_allocated()
        peak = torch.cuda.max_memory_allocated()
        metrics = (ms, peak/2**20, torch.cuda.max_memory_reserved()/2**20,
                   (peak-resident_before)/2**20, (resident_after-resident_before)/2**20,
                   screen_ms[0], generation_ms)
        print("graph", candidate, "validation", validate,
              "ms/allocated/reserved/peak_delta/resident_delta/screen_ms/generation_ms", metrics,
              "screen_ms", screen_ms, "generation_ms", generation_ms,
              "captures/replays/setup_ms", stats, flush=True)
        return metrics, (logits, tokens, verdicts, dit, [np.asarray(im).copy() for im in images])

    first_pair = (True, False) if args.order == "candidate-first" else (False, True)
    print("order:", args.order, "prompt:", repr(args.prompt), flush=True)
    validation = {}
    for candidate in first_pair:
        _, validation[candidate] = run(candidate, True)
    a, b = validation.pop(False), validation.pop(True)
    for name, aa, bb in zip(("logits", "tokens", "verdict", "DiT", "image"), a, b):
        assert len(aa) == len(bb) and len(aa) > 0, name
        equal = all(torch.equal(x,y) if isinstance(x, torch.Tensor)
                    else np.array_equal(x,y) if isinstance(x, np.ndarray)
                    else x == y for x,y in zip(aa,bb))
        print(name, "exact:", equal, "count:", len(aa), flush=True)
        assert equal, name + " mismatch; reject candidate"
    del a, b
    for _ in range(args.warmup):
        for candidate in first_pair:
            run(candidate)
    torch.cuda.synchronize()
    steady_resident = torch.cuda.memory_allocated()
    results = {False: [], True: []}
    by_order = {"baseline-first": [], "candidate-first": []}
    for i in range(args.repeats):
        pair = first_pair if args.order != "alternating" or i % 2 == 0 else first_pair[::-1]
        pair_ms = {}
        for candidate in pair:
            m, _ = run(candidate)
            results[candidate].append(m)
            pair_ms[candidate] = m[0]
        label = "candidate-first" if pair[0] else "baseline-first"
        by_order[label].append((pair_ms[False], pair_ms[True]))
    for label, pairs in by_order.items():
        if pairs:
            base, opt = map(statistics.median, zip(*pairs))
            print("timed pair order:", label, "pairs:", len(pairs),
                  "baseline_ms:", base, "optimized_ms:", opt,
                  "median paired speedup:", statistics.median(a/b for a,b in pairs),
                  "latency reduction %:", 100*(1-opt/base), flush=True)
    med = {k: [statistics.median(col) for col in zip(*v)] for k,v in results.items()}
    resident_drift = (torch.cuda.memory_allocated()-steady_resident)/2**20
    print("steady-state resident drift MiB:", resident_drift, flush=True)
    print("median ms/allocated/reserved/peak_delta/resident_delta/screen_ms/generation_ms:", med, flush=True)
    for label, col in (("Full request (screening included)", 0),
                       ("Mandatory screening", 5),
                       ("Post-screen generation", 6)):
        base, opt = med[False][col], med[True][col]
        print(f"{label}: baseline={base:.3f} ms optimized={opt:.3f} ms "
              f"reduction={100*(1-opt/base):.2f}% speedup={base/opt:.4f}x", flush=True)
    print("speedup:", med[False][0]/med[True][0],
          "allocated delta MiB:", med[True][1]-med[False][1],
          "reserved delta MiB:", med[True][2]-med[False][2], flush=True)
    assert resident_drift <= 1.0, "Persistent GPU allocations grew after warmup; investigate before accepting"


if __name__ == "__main__":
    main()
