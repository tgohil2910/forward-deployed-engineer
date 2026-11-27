_Forward Deployed Engineer · Phase 3 · Step 6A_

  # 3.1 Step 6A: Tool Use, Constrained Decoding & Core Agent Loops (ReAct, Plan-Execute, Reflection, HITL)

  > Turn passive chat APIs into reliable action-taking agents with schema-constrained tool calling, bounded control loops, self-reflection, and Human-in-the-Loop (HITL) approvals.

  

  
  

## 01 Learning Objectives

- Compare structured JSON-schema Function Calling and grammar-based Constrained Decoding (FSM logit masking).
- Implement bounded ReAct, Plan-and-Execute, and Critic/Reflection loops with explicit step limits and token budgets.
- Insert deterministic Human-in-the-Loop (HITL) interrupt gates before irreversible enterprise side effects (refunds, DB writes, emails).

## 02 Function Calling & Constrained Decoding

Agents fail in production when tool arguments parse unreliably (missing quotes, hallucinated enum values, wrong integer types). Two complementary mechanisms eliminate malformed actions:

  - **Strict Function Calling / Tool Schemas:** The model emits structured JSON tool invocations conforming to JSON Schema / Pydantic types, executed by your host runtime—the LLM never directly executes code inside weights.

  - **Constrained Decoding (Guided FSM):** On self-hosted engines (vLLM / Outlines / XGrammar), the JSON Schema compiles into a finite-state machine that masks invalid next tokens at *logit sampling time*, guaranteeing **100% syntactically valid schema outputs** on every decode.

## 03 Agent Loops: ReAct, Plan-and-Execute & Reflection

| Loop Architecture | Control Flow | Strengths | Best Customer Fit |
| --- | --- | --- | --- |
| ReAct (Reason + Act) | Thought → Tool Call → Observation → Repeat | Adaptive to unexpected tool errors mid-flight | Live customer troubleshooting, support triage |
| Plan-and-Execute | Planner generates full DAG/step list; lightweight workers execute steps | Predictable cost, easy progress UI, parallelizable | Report generation, onboarding checklists, ETL workflows |
| Reflection (Generator + Critic) | Draft output checked against rubric/tests; feeds critiques back into revision | Substantially boosts SQL/code/compliance correctness | Automated PR review, policy compliance drafting |

```python
from typing import Callable, Dict

def run_bounded_react(
    tools: Dict[str, Callable],
    llm_step: Callable[[list], dict],
    goal: str,
    max_steps: int = 6,
    hitl_approve: Callable[[str, dict], bool] | None = None,
) -> dict:
    trace = [{"role": "user", "content": goal}]
    destructive = {"issue_refund", "delete_record", "send_external_email"}

    for step in range(1, max_steps + 1):
        action = llm_step(trace)
        if action["type"] == "final":
            return {"status": "completed", "steps": step, "answer": action["content"], "trace": trace}

        tname, args = action["tool"], action["args"]
        if tname in destructive:
            approved = hitl_approve(tname, args) if hitl_approve else False
            if not approved:
                trace.append({"role": "tool", "content": f"HITL_DENIED for {tname}"})
                continue

        if tname not in tools:
            trace.append({"role": "tool", "content": f"ERROR: unknown tool {tname}"})
            continue
        obs = tools[tname](**args)
        trace.append({"role": "tool", "content": str(obs)})

    return {"status": "budget_exhausted", "steps": max_steps, "trace": trace}

```

## 04 Human-in-the-Loop (HITL) Approval Gates

In enterprise software, an autonomous agent that sends an unreviewed legal notice or refunds $50,000 is unacceptable. Classify every tool strictly into **Read-Only**, **Reversible Draft**, and **State-Mutating Irreversible**. State-mutating tools pause graph execution, persist checkpoint state, and require explicit human approval (or verified policy rule match) before resuming.

## 05 Hands-On Lab (`phase-03-agents-tools/step-06a-agent-loops/`)

Build `step06a_agent_loops.py` implementing a bounded ReAct loop with `max_steps` enforcement, Pydantic tool argument validation, and an HITL gate protecting an `issue_refund` tool while permitting read-only `lookup_invoice` calls autonomously.

## 06 Key Takeaways

- Constrained decoding guarantees schema compliance mathematically at the logit layer.
- Every agent loop needs hard step/token budgets to prevent infinite retry burn.
- HITL checkpoints separate safe autonomous productivity from catastrophic side effects.

## 07 Included GitHub Lesson Pages & Videos (8)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [What is an AI Agent? How It Works](https://outcomeschool.com/blog/ai-agent) | Lesson Article |
| 02 | [How does Function Calling work in LLMs?](https://outcomeschool.com/blog/how-does-function-calling-work-in-llms) | Lesson Article |
| 03 | [How does Constrained Decoding work?](https://outcomeschool.com/blog/constrained-decoding) | Lesson Article |
| 04 | [What is an AI Agent Loop?](https://outcomeschool.com/blog/ai-agent-loop) | Lesson Article |
| 05 | [What is a ReAct Agent?](https://outcomeschool.com/blog/react-agent) | Lesson Article |
| 06 | [What is a Plan-and-Execute Agent?](https://outcomeschool.com/blog/plan-and-execute-agent) | Lesson Article |
| 07 | [What is a Reflection Agent?](https://outcomeschool.com/blog/reflection-agent) | Lesson Article |
| 08 | [How do Human-in-the-Loop agents work?](https://outcomeschool.com/blog/human-in-the-loop-agents) | Lesson Article |
