_Forward Deployed Engineer · Phase 4 · Step 8A_

  # 4.1 Step 8A: LLM & Agent Evaluation (Golden Datasets, Metrics & LLM-as-a-Judge)

  > Prove measurable business value before hardening: construct golden datasets, track retrieval and agent trajectory metrics, and build calibrated LLM-as-a-Judge graders.

  

  
  

## 01 Learning Objectives

- Replace 'looks good to me' vibe checks with repeatable golden test suites stratified by customer difficulty.
- Measure RAG Retrieval (Recall@k, MRR), Generation (Faithfulness, Answer Relevance), and Agent Execution (Tool Selection Accuracy, Trajectory Efficiency).
- Build calibrated LLM-as-a-Judge pipelines immune to position bias, verbosity bias, and score drift.

## 02 Why Evals Are the Single Biggest FDE Differentiator

In enterprise pilots, stakeholders stall when AI feels unreliable ("it messed up a demo once"). An FDE unblocks adoption by publishing a live scorecard: *"Across 250 historical support tickets, v2 improved Citation Faithfulness from 74% to 95% and cut wrong escalations by 68%."*

| System Layer | Deterministic Checks (Fast, $0) | Semantic / Model-Graded Metrics |
| --- | --- | --- |
| Retrieval (RAG) | Recall@k, Precision@k, MRR against labeled chunk IDs | Context Relevance & Context Sufficiency |
| Generation | Valid JSON/Pydantic, regex citation tags, latency/cost SLA | Faithfulness (supported by chunks), Groundedness, Completeness |
| Agentic Trajectory | Exact expected tool call sequence, loop termination, zero policy violations | Reasoning step coherence, optimal plan efficiency |

## 03 LLM-as-a-Judge Best Practices & Bias Mitigation

Human labeling cannot run inside every CI commit. **LLM-as-a-Judge** scales grading—provided you eliminate common failure modes:

  - **Binary / Coarse Anchored Rubrics:** Ask for discrete scores (Pass/Fail or 1–3 with explicit rubric criteria) rather than vague 1–100 floats.

  - **Require Chain-of-Thought Rationale First:** Force the judge to output `reasoning` *before* emitting the final boolean/score field.

  - **Calibrate Against Human Experts:** Measure Cohen's Kappa or raw agreement on a 50-sample human-labeled subset; iterate the judge prompt until agreement hits ≥ 85%.

  - **Counter Pairwise Position Bias:** In A/B side-by-side comparisons, evaluate both `(A, B)` and `(B, A)` orders and treat swaps as ties.

```python
from pydantic import BaseModel, Field

class JudgeVerdict(BaseModel):
    reasoning: str = Field(..., description="Step-by-step check against retrieved evidence")
    supported_claims: int
    total_claims: int
    faithful: bool

def compute_faithfulness(verdicts: list[JudgeVerdict]) -> dict:
    total = max(len(verdicts), 1)
    pass_rate = sum(1 for v in verdicts if v.faithful) / total
    claim_ratio = sum(v.supported_claims for v in verdicts) / max(sum(v.total_claims for v in verdicts), 1)
    return {"case_pass_rate": round(pass_rate, 4), "claim_faithfulness": round(claim_ratio, 4)}

```

## 04 Hands-On Lab (`phase-04-evals-security/step-08a-llm-agent-eval/`)

Create `step08a_eval_harness.py` defining a 15-case golden RAG + Tool-Calling dataset, deterministic Recall@k + schema checks, and a calibrated judge rubric evaluator reporting regression diffs between baseline and candidate prompt configs.

## 05 Key Takeaways

- Never tune prompts or swap models blindly without locking a golden dataset first.
- Grade retrieval and generation separately so you immediately know whether failures stem from missing docs or bad synthesis.
- Always calibrate LLM-as-a-Judge rubrics against human ground truth and counter position/verbosity bias.

## 06 Included GitHub Lesson Pages & Videos (3)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [What is LLM Evaluation? Metrics, Benchmarks, and Methods Explained](https://outcomeschool.com/blog/llm-evaluation) | Lesson Article |
| 02 | [What is LLM as a Judge?](https://outcomeschool.com/blog/llm-as-a-judge) | Lesson Article |
| 03 | [How to Evaluate AI Agents? Metrics, Methods, and Best Practices](https://outcomeschool.com/blog/ai-agent-evaluation) | Lesson Article |
