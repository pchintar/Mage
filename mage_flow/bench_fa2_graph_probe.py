"""Standalone FA2 cache-kernel CUDA Graph feasibility probe, no model changes."""
import torch
from flash_attn import flash_attn_func, flash_attn_with_kvcache


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    device, dtype = "cuda", torch.bfloat16
    capacity, nq, nkv, hd = 3200, 32, 8, 128
    shape = (1, capacity, nkv, hd)
    original_k = torch.randn(shape, device=device, dtype=dtype)
    original_v = torch.randn_like(original_k)
    kcache, vcache = original_k.clone(), original_v.clone()
    q = torch.randn((1, 1, nq, hd), device=device, dtype=dtype)
    k = torch.randn((1, 1, nkv, hd), device=device, dtype=dtype)
    v = torch.randn_like(k)
    length = torch.tensor([2929], device=device, dtype=torch.int32)
    scale = hd ** -0.5

    print("GPU:", torch.cuda.get_device_name(), "FA2 BF16 single-token GQA")
    print("Match FA2 block geometry and dense kernel dispatch (separate device-side append)")
    lengths = (16, 127, 128, 1023, 1024, 1050, 2929, 2930, 2943,
               2944, 2955, 3071, 3072, 3100)
    groups = {}
    for n in lengths:
        bucket = ((n + 1 + 127) // 128) * 128
        groups.setdefault(bucket, []).append(n)
    all_exact = True
    for bucket, ns in groups.items():
        # Dense FA2 chooses partitions based on ceil(actual length / 128).
        # Native FA2 uses allocated sequence extent; match that block count.
        kc, vc = kcache[:, :bucket], vcache[:, :bucket]
        length.fill_(ns[0])

        def native():
            # FA2 v2.8.3 forces its split-K kernel when k/v append arguments
            # are provided, even at lengths where dense FA2 uses regular
            # attention. Append separately on device to preserve dispatch.
            index = length.to(torch.int64)
            kc.index_copy_(1, index, k)
            vc.index_copy_(1, index, v)
            return flash_attn_with_kvcache(q, kc, vc,
                                          cache_seqlens=length + 1, causal=True,
                                          softmax_scale=scale)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                native()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = native()
        torch.cuda.synchronize()
        for n in ns:
            for seed in range(3):
                q.normal_()
                k.normal_()
                v.normal_()
                length.fill_(n)
                ref_k = torch.cat((original_k[:, :n], k), dim=1)
                ref_v = torch.cat((original_v[:, :n], v), dim=1)
                ref = flash_attn_func(q, ref_k, ref_v, causal=True, softmax_scale=scale)
                kcache.copy_(original_k)
                vcache.copy_(original_v)
                eager = native()
                kcache.copy_(original_k)
                vcache.copy_(original_v)
                graph.replay()
                torch.cuda.synchronize()
                eager_exact = torch.equal(ref, eager)
                graph_exact = torch.equal(eager, graph_out)
                cache_exact = (torch.equal(kcache[:, :n+1], ref_k)
                               and torch.equal(vcache[:, :n+1], ref_v)
                               and torch.equal(kcache[:, n+1:], original_k[:, n+1:])
                               and torch.equal(vcache[:, n+1:], original_v[:, n+1:]))
                all_exact &= eager_exact and graph_exact and cache_exact
                print("len", n, "bucket", bucket, "trial", seed,
                      "dense/native exact:", eager_exact, "native/graph exact:", graph_exact,
                      "cache exact:", cache_exact,
                      "max_abs:", (ref.float()-eager.float()).abs().max().item(), flush=True)
        del graph_out, graph
    print("all exact:", all_exact, flush=True)
    assert all_exact, "Native cache/graph probe is not bitwise equivalent"


if __name__ == "__main__":
    main()
