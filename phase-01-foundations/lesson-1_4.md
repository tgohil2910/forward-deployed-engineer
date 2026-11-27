_Forward Deployed Engineer · Phase 1 · Step 3_

  # 1.4 Step 3: Choosing the Right Customer Model (SLMs, LRMs, MoE, VLMs & Routing)

  > Eliminate single-model lock-in: compare SLMs, Large Reasoning Models (LRMs), Mixture of Experts (MoE), Multimodal VLMs, and implement cost/latency-aware LLM routing.

  

  
  

## 01 Learning Objectives

- Match customer tasks across Small Language Models (SLMs), Frontier Dense Models, MoE architectures, and test-time Large Reasoning Models (LRMs).
- Architect Multimodal / Vision-Language Model (VLM) workflows for messy customer inputs (invoices, diagrams, screenshots) while controlling image token cost.
- Implement a tiered Semantic + Complexity LLM Router that sends simple queries to fast low-cost models and hard queries to reasoning models with graceful fallbacks.

## 02 No Single Best Model: Model Archetypes Explained

In enterprise engagements, defaulting every request to the largest frontier reasoning model destroys unit margins and blows latency SLAs. An FDE picks deliberately across four modern model families:

| Model Archetype | How It Works | Best Enterprise Use Cases | Watchouts |
| --- | --- | --- | --- |
| Small Language Models (SLMs, 1B–14B) | Compact dense weights fit on single consumer/edge GPU or even CPU | Classification, PII scrubbing, entity extraction, fast RAG synthesis, offline/on-prem | Weaker multi-hop synthesis & subtle edge reasoning |
| Mixture of Experts (MoE) | Sparsely activates e.g. 2–8 expert MLPs out of 64+ per token via a gating router | High capability at low active FLOPs/token (fast decode relative to total parameter count) | Still requires massive total VRAM to hold inactive experts when self-hosting |
| Large Reasoning Models (LRMs) | Allocates test-time compute to hidden/visible chain-of-thought verification tokens | Complex SQL/code synthesis, legal/financial audit logic, planning graphs | High TTFT & hidden reasoning token bills; overkill for simple FAQ chat |
| Vision-Language Models (VLMs) | Pairs a ViT image patch encoder + cross-modal projector directly into an LLM backbone | Scanned PDFs with tables, engineering blueprints, UI debugging, shelf inspection | High-resolution tiles explode input tokens (often 700–1,600+ tokens/page) |

## 03 Multimodal & Vision-Language Pipelines (VLMs)

Enterprise documents are rarely clean Markdown—they arrive as multi-column PDFs, handwritten forms, architecture diagrams, and dashboard screenshots. Traditional OCR loses spatial hierarchy (such as which row header aligns with a footnote).

A modern VLM converts image tiles into patch embeddings aligned with text token space. As an FDE, balance accuracy vs. token cost via **two-stage visual triage**: run lightweight layout/text extraction first, and invoke a VLM only on pages containing dense charts, complex merged tables, or low OCR confidence.

## 04 LLM Routing Architecture: Cascading & Semantic Classification

LLM Routing inspects an incoming query's complexity, domain sensitivity, and latency budget to dispatch it to the optimal tier:

> **Diagram:** Tiered LLM Routing Architecture · Latency & Cost Cascade (<15ms Router Overhead) (see visual diagram in LMS / Course Materials)

```python
from enum import Enum
from pydantic import BaseModel

class ModelTier(str, Enum):
    SLM_FAST = "slm-8b-fast"
    MID_MOE = "moe-balanced"
    LRM_DEEP = "lrm-reasoning"
    VLM_VISION = "vlm-multimodal"

class RouteRequest(BaseModel):
    prompt: str
    has_images: bool = False
    requires_formal_proof_or_codegen: bool = False
    max_latency_ms: int = 2000

def route_query(req: RouteRequest) -> dict:
    if req.has_images:
        return {"tier": ModelTier.VLM_VISION, "reason": "Visual payload requires patch encoder"}
    low = req.prompt.lower()
    hard_signals = ("reconcile", "sql migration", "root cause", "compare contracts", "prove")
    if req.requires_formal_proof_or_codegen or any(k in low for k in hard_signals):
        if req.max_latency_ms >= 1500:
            return {"tier": ModelTier.LRM_DEEP, "reason": "Multi-step reasoning within budget"}
        return {"tier": ModelTier.MID_MOE, "reason": "Complex query capped by tight SLA"}
    if len(req.prompt) < 180:
        return {"tier": ModelTier.SLM_FAST, "reason": "Short routine request optimal for SLM"}
    return {"tier": ModelTier.MID_MOE, "reason": "General synthesis default"}

```

## 05 Hands-On Lab (`phase-01-foundations/step-03-model-selection-routing/`)

Build `step03_llm_router.py` that simulates a 1,000-query enterprise support workload mix (60% routine FAQ/triage, 25% standard RAG, 10% complex multi-doc reconciliation, 5% image invoices). Compute total token spend, p95 simulated latency, and savings percentage comparing Always-LRM vs. Tiered LLM Routing, plus verify cascade escalation when confidence logprobs fall below threshold.

## 06 Key Takeaways

- Pick across SLMs, MoEs, LRMs, and VLMs using measurable customer constraints (cost, latency, privacy, visual fidelity).
- MoE accelerates decode speed via sparse active weights, while LRMs trade latency and reasoning tokens for hard verification accuracy.
- Tiered LLM routing cuts AI spend by 50–80% while reserving frontier reasoning power for queries that truly require it.

## 07 Included GitHub Lesson Pages & Videos (6)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [What are Small Language Models (SLMs)?](https://outcomeschool.com/blog/small-language-models-slms) | Lesson Article |
| 02 | [What are Large Reasoning Models (LRMs)?](https://outcomeschool.com/blog/large-reasoning-models) | Lesson Article |
| 03 | [What is Mixture of Experts (MoE)?](https://outcomeschool.com/blog/mixture-of-experts) | Lesson Article |
| 04 | [What is Multimodal AI?](https://outcomeschool.com/blog/multimodal-ai) | Lesson Article |
| 05 | [How does a Vision-Language Model (VLM) work?](https://outcomeschool.com/blog/vision-language-model-vlm) | Lesson Article |
| 06 | [What is LLM Routing? How to Send Each Query to the Right LLM](https://outcomeschool.com/blog/llm-routing) | Lesson Article |
