_Forward Deployed Engineer · Phase 5 · Step 10A_

  # 5.1 Step 10A: LLM Inference Internals (Prefill vs Decode, GPU VRAM, KV Cache, PagedAttention & Batching)

  > Understand why inference costs what it costs: dissect compute-bound Prefill vs memory-bandwidth-bound Decode, size GPU VRAM accurately, and master KV caching, PagedAttention, and Continuous Batching.

  

  
  

## 01 Learning Objectives

- Contrast the compute-bound Prefill phase (governs TTFT) from the HBM-memory-bandwidth-bound Decode phase (governs TPOT/ITL).
- Calculate exact GPU VRAM footprint across Model Weights + KV Cache + Activations for any batch size and context length.
- Explain how vLLM's PagedAttention eliminates KV memory fragmentation and how Continuous Batching multiplies cluster throughput.

## 02 Prefill vs. Decode: Two Totally Different Hardware Bottlenecks

Every LLM generation executes two distinct phases with opposite hardware profiles:

| Phase | Operation | Bottleneck | User-Facing Metric |
| --- | --- | --- | --- |
| 1. Prefill (Prompt Processing) | Processes all input tokens in parallel matrix-matrix multiplies (GEMM) | GPU Tensor Core FLOPS (Compute-bound) | Time to First Token (TTFT) |
| 2. Decode (Token Generation) | Generates 1 output token at a time autoregressively, loading all weights & KV cache per step | GPU HBM Memory Bandwidth (Memory-bound) | Time Per Output Token (TPOT / ITL) |

## 03 KV Cache Math & Exact GPU VRAM Sizing

Without a **KV Cache**, generating token 2,001 would recompute Key and Value projections for all 2,000 previous tokens at every step (`O(L²)` waste). Caching past K/V tensors reduces generation work per token to linear, at the cost of massive VRAM growth:

`KV Bytes per token = 2 (K&V) × num_layers × num_kv_heads × head_dim × dtype_bytes` (notice how Grouped Query Attention, **GQA**, shrinks `num_kv_heads` dramatically!).

```python
def estimate_vram_gb(
    params_b: float,
    precision_bytes: float,  # fp16=2.0, int8=1.0, int4=0.55
    layers: int,
    kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int,
    kv_bytes: float = 2.0,
) -> dict:
    weights_gb = params_b * precision_bytes
    kv_per_tok = 2 * layers * kv_heads * head_dim * kv_bytes
    kv_total_gb = (kv_per_tok * seq_len * batch_size) / (1024 ** 3)
    overhead_gb = 1.5 + 0.1 * weights_gb
    return {
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_total_gb, 2),
        "total_gb": round(weights_gb + kv_total_gb + overhead_gb, 2),
    }

# Example: Llama-3-8B style GQA (32 layers, 8 kv_heads, 128 dim), FP16 weights, batch=32, ctx=8192
print(estimate_vram_gb(8.0, 2.0, 32, 8, 128, 8192, 32))

```

## 04 PagedAttention & Continuous Batching

Naive static batching pads every request to `max_seq_len` and blocks short requests waiting for one 4,000-token essay in the batch to finish—wasting 60%+ GPU VRAM and compute. Modern engines solve both:

  - **PagedAttention (vLLM):** Treats KV cache like OS virtual memory pages (fixed blocks of e.g. 16 tokens), eliminating contiguous pre-allocation fragmentation and enabling zero-copy prefix sharing (`system prompt` pages shared across all concurrent users).

  - **Continuous (Iteration-Level) Batching:** Immediately evicts finished requests at the next token step and injects waiting requests cleanly—driving GPU utilization 4–10× higher under variable traffic.

## 05 Hands-On Lab (`phase-05-optimization-finetuning/step-10a-inference-internals/`)

Write `step10a_vram_capacity_planner.py` implementing a complete GPU VRAM & HBM bandwidth throughput estimator comparing FP16 vs AWQ-INT4 across 8B and 70B GQA architectures, outputting max safe concurrency per A10G (24GB), L40S (48GB), and H100 (80GB) node.

## 06 Key Takeaways

- Prefill bottlenecks on Compute FLOPS (TTFT); Decode bottlenecks on HBM Memory Bandwidth (TPOT).
- GQA + FP8/INT8 KV Cache shrink VRAM consumption dramatically for long-context high-concurrency workloads.
- PagedAttention + Continuous Batching are non-negotiable for cost-efficient self-hosted serving.

## 07 Included GitHub Lesson Pages & Videos (10)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [LLM Inference Optimization](https://outcomeschool.com/blog/llm-inference-optimization) | Lesson Article |
| 02 | [LLM Inference Optimization](https://www.youtube.com/watch?v=jV2sCj4lHYk) | YouTube Video |
| 03 | [Prefill vs Decode: LLM Inference Optimization](https://outcomeschool.com/blog/prefill-vs-decode-llm-inference-optimization) | Lesson Article |
| 04 | [The First-Token Latency Problem in LLMs](https://www.youtube.com/watch?v=XD8DD4cEHu0) | YouTube Video |
| 05 | [How does an LLM use GPU memory?](https://outcomeschool.com/blog/llm-gpu-memory) | Lesson Article |
| 06 | [What is KV Cache in LLMs?](https://outcomeschool.com/blog/kv-cache-in-llms) | Lesson Article |
| 07 | [What is Paged Attention in LLMs?](https://outcomeschool.com/blog/paged-attention-in-llms) | Lesson Article |
| 08 | [What is Continuous Batching in LLMs?](https://outcomeschool.com/blog/continuous-batching-in-llms) | Lesson Article |
| 09 | [What is Speculative Decoding?](https://outcomeschool.com/blog/speculative-decoding) | Lesson Article |
| 10 | [What is Prefill-Decode Disaggregation in LLM Inference?](https://outcomeschool.com/blog/prefill-decode-disaggregation) | Lesson Article |
