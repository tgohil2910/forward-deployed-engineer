_Forward Deployed Engineer · Phase 5 · Step 10B_

  # 5.2 Step 10B: Speculative Decoding, Quantization (GGUF) & Serving Engines (vLLM, SGLang, TensorRT-LLM, llama.cpp)

  > Squeeze maximum tokens/sec per dollar from production hardware using Speculative Decoding, Quantization (GPTQ/AWQ/GGUF/FP8), and engine selection.

  

  
  

## 01 Learning Objectives

- Explain how Speculative Decoding &amp; Multi-Token Draft verification accelerate memory-bound decode up to 2–3&times; losslessly.
- Choose between FP8, AWQ, GPTQ, and GGUF formats across server GPUs vs. local/CPU edge targets.
- Select the right serving stack among vLLM, SGLang (RadixAttention), TensorRT-LLM, llama.cpp, and Ollama.

## 02 Speculative Decoding: Free Decode Speed Without Loss

Because Decode is memory-bandwidth bound, checking 5 draft tokens in a single target-model forward pass takes nearly the *exact same time* as generating 1 token! **Speculative Decoding** pairs a tiny fast draft model (or Eagle/Medusa head) predicting K candidate tokens with a single batched verification pass on the large target model—mathematically preserving the exact target distribution while yielding 2–3× faster decode in high-predictability workloads like code, RAG summarization, and JSON.

## 03 Quantization Formats & Serving Engines Comparison

| Engine / Format | Specialty | Ideal Deployment Scenario |
| --- | --- | --- |
| vLLM (AWQ / FP8 / GPTQ) | PagedAttention + Continuous Batching + OpenAI-compatible server | Default cloud Kubernetes / multi-tenant enterprise GPU serving |
| SGLang (RadixAttention) | Radix-tree prefix cache reuse across multi-turn agents & structured decoding | High-concurrency multi-turn agents & shared-prefix RAG/eval pipelines |
| TensorRT-LLM | NVIDIA kernel fusion, FP8 Tensor Core optimization, inflight batching | Peak-throughput fixed workloads on H100/B200 clusters |
| llama.cpp / Ollama (GGUF) | Zero-dependency C++/Metal/CUDA quantization (Q4_K_M, Q8_0) | Local FDE laptops, air-gapped edge servers, macOS/CPU hybrid nodes |

```bash
# Production vLLM launch with Prefix Caching + AWQ + Constrained Decoding readiness
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-14B-Instruct-AWQ \
  --quantization awq \
  --enable-prefix-caching \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --port 8000

```

## 04 Hands-On Lab (`phase-05-optimization-finetuning/step-10b-quantization-engines/`)

Write `step10b_quant_spec_sim.py` simulating speculative draft acceptance rates (`alpha = 0.75` vs `0.4`, `K = 4`) to calculate net speedup factors, alongside a quantization format decision selector mapping target hardware (Apple Silicon, Edge Jetson, L4 GPU, H100 Cluster) to optimal format + serving engine.

## 05 Key Takeaways

- Speculative decoding converts idle GPU Tensor Core capacity into 2–3&times; lossless decode throughput.
- Use GGUF + llama.cpp/Ollama for local/CPU/edge portability; use vLLM/SGLang with FP8 or AWQ for cloud GPU clusters.
- Always benchmark TTFT, TPOT, and eval degradation post-quantization—never deploy unverified 4-bit drops on reasoning-heavy flows.

## 06 Included GitHub Lesson Pages & Videos (7)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [How does Model Quantization work?](https://outcomeschool.com/blog/how-does-model-quantization-work) | Lesson Article |
| 02 | [How does GGUF work?](https://outcomeschool.com/blog/how-does-gguf-work) | Lesson Article |
| 03 | [How does llama.cpp run LLMs on everyday hardware?](https://outcomeschool.com/blog/how-does-llama-cpp-run-llms-on-everyday-hardware) | Lesson Article |
| 04 | [How does Ollama work?](https://outcomeschool.com/blog/how-does-ollama-work) | Lesson Article |
| 05 | [How does vLLM work?](https://outcomeschool.com/blog/how-does-vllm-work) | Lesson Article |
| 06 | [How does SGLang work?](https://outcomeschool.com/blog/how-does-sglang-work) | Lesson Article |
| 07 | [How does TensorRT-LLM work?](https://outcomeschool.com/blog/how-does-tensorrt-llm-work) | Lesson Article |
