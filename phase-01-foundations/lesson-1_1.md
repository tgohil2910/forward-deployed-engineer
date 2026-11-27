_Forward Deployed Engineer · Phase 1 · Step 0_

  # 1.1 Step 0: What Every FDE Must Know First (LLM, RAG, MCP, Agents, Fine-Tuning & Quantization)

  > Build your mental map of the modern AI stack before writing your first line of customer code: how LLMs, RAG, MCP, Agents, Fine-Tuning, and Quantization fit together.

  

  
  

## 01 Learning Objectives

- Articulate the role of a Forward Deployed Engineer across customer discovery, rapid prototyping, production hardening, and live deployment.
- Map customer bottlenecks cleanly to the six core AI building blocks: LLM, RAG, MCP, Agent, Fine-Tuning, and Quantization.
- Run an enterprise FDE discovery checklist that uncovers data sensitivity, latency SLAs, accuracy targets, and compliance constraints before choosing an architecture.
- Build a modular capability-routing classifier in Python that selects Prompt/RAG/Agent/Fine-Tune strategies from structured customer requirements.

## 02 What Is a Forward Deployed Engineer (FDE)?

A **Forward Deployed Engineer (FDE)** embeds directly with enterprise customers to turn messy, ambiguous business workflows into reliable, production-grade AI software. Unlike an internal platform engineer shielded from customer conversations—or a pure research scientist optimizing benchmark scores offline—an FDE owns the **last mile between frontier AI capabilities and real customer impact**.

**Core FDE Mandate:** Customers do not buy models; they buy resolved business pain—faster claims adjudication, accurate tier-2 support deflection, audited contract review, or sub-second voice scheduling. An FDE ships working software early, measures real value quantitatively, and hardens the prototype for production scale.

| Dimension | Traditional SWE | ML Research Engineer | Forward Deployed Engineer (FDE) |
| --- | --- | --- | --- |
| Primary Focus | Deterministic APIs & CRUD reliability | Novel architectures & offline SOTA | End-to-end customer AI productization |
| Data Reality | Clean relational/event schemas | Curated benchmark datasets | Messy PDFs, legacy ERPs, tribal knowledge |
| Success Metric | Uptime & p99 API latency | Perplexity, MMLU, HumanEval | Business KPI lift, Eval pass rate & ROI |
| Customer Loop | Indirect via PM specs | Rarely customer-facing | Daily discovery, live demos & rapid iteration |

## 03 The FDE 7-Phase Engagement Lifecycle

Every high-stakes customer deployment follows the same structured engineering loop rather than ad-hoc prompting:

Diagram · The FDE 7-Phase Engagement Lifecycle

Notice why prototyping sits *after* discovery and model selection, and why proving value with quantitative evals comes *before* heavy optimization or fine-tuning. Prematurely fine-tuning a 70B model or deploying multi-agent swarms before proving retrieval precision wastes weeks of engagement budget.

## 04 The Six Pillars Every FDE Explains on Day One

In customer architecture reviews, stakeholders routinely conflate RAG with fine-tuning, or assume "an agent" is a single LLM API call. Use this crisp capability matrix to align engineering and executive teams:

| Building Block | What Problem It Solves | When to Reach for It First | Operational Cost / Risk |
| --- | --- | --- | --- |
| LLM (Large Language Model) | General reasoning, synthesis, extraction, and language generation | Every text/reasoning workflow baseline | Hallucinations when ungrounded; variable token latency |
| RAG (Retrieval-Augmented Generation) | Injecting fresh, private, auditable enterprise facts at inference time | Customer data changes daily or requires exact source citations | Garbage-in retrieval ruins generation; requires chunking & evals |
| MCP (Model Context Protocol) | Standardized client-server interface for external tools, DBs & resources | Connecting LLMs safely across heterogeneous SaaS/on-prem tools | Permission boundaries & schema design are critical |
| AI Agent | Multi-step autonomous goal execution with tools, state & branching loops | Workflows where steps cannot be statically hardcoded upfront | Runaway token loops, non-determinism, harder QA |
| Fine-Tuning (SFT / LoRA / DPO) | Teaching strict domain style, specialized taxonomy, or compact SLM skill | Prompting + RAG hits a behavioral ceiling or cost requires 8B over 70B | Requires clean labeled datasets & drift maintenance |
| Quantization (INT8 / INT4 / GGUF) | Shrinking weight precision to fit tighter VRAM & boost decode throughput | Self-hosting, edge/on-device deployment, or margin compression | Aggressive 2–3 bit drops complex reasoning accuracy |

## 05 Decision Framework in Code: Customer Scoping Matrix

Operationalize Step 0 as executable engineering triage. Below is a concrete Python architecture recommender that encodes FDE discovery constraints into reproducible recommendations:

```python
from dataclasses import dataclass
from typing import List

@dataclass
class EngagementProfile:
    uses_private_changing_docs: bool
    needs_strict_citations: bool
    multi_step_external_actions: bool
    sub_500ms_latency_budget: bool
    on_prem_vram_gb: int
    needs_custom_format_or_tone: bool
    labeled_examples_count: int

def recommend_fde_stack(p: EngagementProfile) -> dict:
    pillars: List[str] = ["Baseline LLM + Structured Outputs"]
    warnings: List[str] = []

    if p.uses_private_changing_docs or p.needs_strict_citations:
        pillars.append("Hybrid RAG (BM25 + Dense + Reranker + Citation Enforcement)")
    if p.multi_step_external_actions:
        pillars.append("Bounded Agent Loop + MCP Tool Servers + HITL Checkpoints")
    if p.needs_custom_format_or_tone and p.labeled_examples_count >= 500:
        pillars.append("LoRA / SFT Specialization on Compact Model")
    elif p.needs_custom_format_or_tone:
        warnings.append("Defer fine-tuning: collect >=500 verified golden traces first; use few-shot + schemas now.")
    if p.on_prem_vram_gb > 0 and p.on_prem_vram_gb
