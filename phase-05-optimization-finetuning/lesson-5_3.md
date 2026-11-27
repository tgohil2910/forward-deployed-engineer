_Forward Deployed Engineer · Phase 5 · Step 11_

  # 5.3 Step 11: Fine-Tuning & Alignment (SFT, LoRA, Distillation, Continual Learning, RLHF & DPO)

  > Know when and how to update model weights safely: SFT, LoRA/QLoRA adapters, Knowledge Distillation from Frontier-to-SLM, Continual Learning without catastrophic forgetting, RLHF, and DPO.

  

  
  

## 01 Learning Objectives

- Diagnose whether a customer bottleneck requires Prompt/RAG vs. SFT/LoRA vs. Preference Alignment (DPO/RLHF).
- Explain LoRA low-rank adapter math (<code>W' = W + B&middot;A</code>), hyperparameter selection (<code>r</code>, <code>alpha</code>, target modules), and 4-bit QLoRA.
- Distill an expensive frontier teacher model's reasoning traces into a 10&times; cheaper 8B SLM while preventing catastrophic forgetting.

## 02 SFT, LoRA & Knowledge Distillation

Once prompting + RAG hit a behavioral ceiling—or unit economics demand compressing a frontier 70B/API workflow down into a fast 8B local model—FDEs reach for targeted weight adaptation:

  - **Supervised Fine-Tuning (SFT):** Teaches consistent output schemas, tone, domain taxonomy, and tool formatting on curated `(instruction, ideal_response)` pairs.

  - **LoRA (Low-Rank Adaptation):** Freezes pretrained weights `W ∈ R^(d×k)` and learns two tiny matrices `B ∈ R^(d×r)`, `A ∈ R^(r×k)` with rank `r &ll; d` (e.g. 16 or 32). Cuts trainable parameters by >99%, avoids catastrophic forgetting, and lets one base GPU serve multiple customer adapters concurrently!

  - **Knowledge Distillation:** Run an expensive teacher (frontier LRM) offline across 5,000 customer inputs, validate outputs via your golden eval judge, and SFT-train a compact 3B–8B student model to reproduce teacher quality at <100ms latency.

## 03 Continual Learning, RLHF & Direct Preference Optimization (DPO)

| Alignment / Adaptation Technique | Training Signal | When to Use in Production |
| --- | --- | --- |
| SFT + LoRA | Curated high-quality demonstration pairs | Adapting format, tone, tool syntax, or distilled domain skills |
| DPO (Direct Preference Optimization) | (prompt, chosen_response, rejected_response) pairs without a separate Reward Model | Fixing subtle tone/refusal/hallucination edge cases where SFT alone still drifts |
| RLHF / GRPO | Online PPO/GRPO policy updates scored by Reward Model or verifiable unit tests | Reasoning/coding/math optimization with automated verifiable rewards |
| Continual Learning (Replay Mix) | Blending ~15–25% general capability anchor data with new domain updates | Preventing catastrophic regression on general instructions after domain updates |

```python
import math

def lora_param_count(hidden_dim: int, num_layers: int, rank: int = 16, proj_matrices_per_layer: int = 4) -> dict:
    # A (hidden_dim x rank) + B (rank x hidden_dim) per linear projection
    per_proj = 2 * hidden_dim * rank
    total_lora = per_proj * proj_matrices_per_layer * num_layers
    approx_base = (hidden_dim ** 2) * proj_matrices_per_layer * num_layers
    return {
        "trainable_lora_params": total_lora,
        "frozen_proj_params": approx_base,
        "trainable_pct": round(100.0 * total_lora / max(approx_base, 1), 3),
    }

print(lora_param_count(hidden_dim=4096, num_layers=32, rank=16))

```

## 04 Hands-On Lab (`phase-05-optimization-finetuning/step-11-finetuning-alignment/`)

Write `step11_lora_distill_prep.py` that sanitizes raw logged traces into leakage-free SFT and DPO `(prompt, chosen, rejected)` JSONL splits with replay-buffer mixing, verifies zero duplicate train/eval prompts, and computes LoRA parameter/VRAM savings.

## 05 Key Takeaways

- Collect 500+ verified production traces from Phase 4 observability before starting SFT or Distillation.
- LoRA enables multi-tenant adapter serving on a single shared GPU base checkpoint.
- Use DPO over full RLHF when you have clean chosen/rejected pairs; mix general replay samples to avoid catastrophic forgetting.

## 06 Included GitHub Lesson Pages & Videos (8)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [How does Fine-Tuning work?](https://outcomeschool.com/blog/how-does-fine-tuning-work) | Lesson Article |
| 02 | [How does Instruction Tuning work?](https://outcomeschool.com/blog/instruction-tuning) | Lesson Article |
| 03 | [What is LoRA (Low-Rank Adaptation)?](https://outcomeschool.com/blog/lora-low-rank-adaptation-of-llms) | Lesson Article |
| 04 | [How does Prefix Tuning work?](https://outcomeschool.com/blog/how-does-prefix-tuning-work) | Lesson Article |
| 05 | [How does Knowledge Distillation work?](https://outcomeschool.com/blog/how-does-knowledge-distillation-work) | Lesson Article |
| 06 | [What is Continual Learning in LLMs? Solving Catastrophic Forgetting](https://outcomeschool.com/blog/continual-learning-in-llms) | Lesson Article |
| 07 | [What is RLHF? Reinforcement Learning from Human Feedback Explained](https://outcomeschool.com/blog/reinforcement-learning-from-human-feedback-rlhf) | Lesson Article |
| 08 | [What is Direct Preference Optimization (DPO)?](https://outcomeschool.com/blog/direct-preference-optimization-dpo) | Lesson Article |
