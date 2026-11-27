_Forward Deployed Engineer · Phase 6 · Step 12A_

  # 6.1 Step 12A: AI Compute Hardware & Serving Topologies (GPU, CUDA, TPU, LPU & Cloud vs On-Device)

  > Make defensible infrastructure decisions for enterprise CTOs: compare GPU/CUDA, TPU, and SRAM LPU chips alongside Cloud, VPC/On-Prem, and On-Device edge trade-offs.

  

  
  

## 01 Learning Objectives

- Compare GPUs (CUDA + HBM), TPUs (Systolic Arrays + ICI interconnect), and LPUs (Deterministic SRAM memory bandwidth) on real FDE workloads.
- Architect Cloud API vs. Private VPC Self-Hosted vs. Hybrid Edge/On-Device deployments across compliance, latency, and CapEx/OpEx lines.
- Calculate crossover traffic thresholds where self-hosting dedicated GPUs beats per-token SaaS API pricing.

## 02 GPUs, CUDA, TPUs & LPUs Explained for FDEs

| Compute Architecture | Memory & Parallelism Design | FDE Workload Sweet Spot |
| --- | --- | --- |
| NVIDIA GPUs (CUDA + HBM3/e) | Thousands of parallel Tensor/CUDA cores + high-capacity HBM (24–192GB) + NVLink | Universal standard for training, LoRA, vLLM/SGLang flexible multi-model clusters |
| Google TPUs | Massive 2D systolic matrix arrays + ultra-fast chip-to-chip ICI torus mesh | Large-scale pretraining & batched TPU-native inference pods |
| LPUs (Language Processing Units) | Deterministic compiler scheduling + ultra-fast on-chip SRAM (>80 TB/s bandwidth) | Ultra-low-latency streaming decode (>500 tok/s) for real-time voice & agent UIs |

## 03 Cloud API vs. Private VPC vs. On-Device Edge

Regulated customers (banks, hospitals, defense contractors) routinely ban external public model APIs. Evaluate deployment topology cleanly on four axes:

```python
def monthly_api_vs_gpu_breakeven(
    monthly_requests: int,
    avg_in_tokens: int,
    avg_out_tokens: int,
    api_in_per_1m: float,
    api_out_per_1m: float,
    gpu_monthly_cost: float,
    gpu_sustained_tps: float,
) -> dict:
    api_cost = (monthly_requests * avg_in_tokens / 1e6) * api_in_per_1m + (
        monthly_requests * avg_out_tokens / 1e6
    ) * api_out_per_1m
    needed_tokens = monthly_requests * (avg_in_tokens * 0.2 + avg_out_tokens)
    capacity_tokens = gpu_sustained_tps * 86400 * 30 * 0.35  # 35% avg utilization headroom
    gpus_needed = max(1, int(-(-needed_tokens // capacity_tokens)))
    self_host_cost = gpus_needed * gpu_monthly_cost
    return {
        "api_monthly_usd": round(api_cost, 2),
        "self_host_gpus_needed": gpus_needed,
        "self_host_monthly_usd": round(self_host_cost, 2),
        "cheaper_option": "self_host" if self_host_cost < api_cost else "managed_api",
    }

```

## 04 Hands-On Lab (`phase-06-system-design/step-12a-hardware-deployment/`)

Run `step12a_infra_tco.py` to compute the exact monthly crossover volume across 3 customer traffic profiles (startup SaaS, mid-market contact center, high-volume document extraction), outputting CapEx/OpEx recommendations.

## 05 Key Takeaways

- CUDA GPUs dominate ecosystem flexibility; SRAM LPUs win extreme low-latency decode; TPUs excel at massive systolic scale.
- Never self-host GPUs for low bursty traffic—managed APIs win at low utilization; self-hosting wins above ~35–40% sustained GPU utilization or strict data-residency mandates.

## 06 Included GitHub Lesson Pages & Videos (5)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [How does a GPU work for Deep Learning?](https://outcomeschool.com/blog/how-does-a-gpu-work-for-deep-learning) | Lesson Article |
| 02 | [How do CUDA Kernels work?](https://outcomeschool.com/blog/how-do-cuda-kernels-work) | Lesson Article |
| 03 | [How does a Google TPU work?](https://outcomeschool.com/blog/how-does-a-google-tpu-work) | Lesson Article |
| 04 | [How does an LPU work?](https://outcomeschool.com/blog/how-does-an-lpu-work) | Lesson Article |
| 05 | [Cloud vs On-device Model Deployment](https://outcomeschool.com/blog/cloud-vs-on-device-model-deployment) | Lesson Article |
