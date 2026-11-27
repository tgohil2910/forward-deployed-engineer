_Forward Deployed Engineer · Phase 2 · Step 4_

  # 2.1 Step 4: Prompt Engineering & Context Engineering

  > Move beyond fragile prompt tricks to Context Engineering: instruction hierarchy, XML sandboxing, structured schemas, context compaction, and KV prompt caching.

  

  
  

## 01 Learning Objectives

- Author deterministic, version-controlled system prompts with strict instruction hierarchy and explicit refusal/abstention boundaries.
- Contrast Prompt Engineering (phrasing instructions) with Context Engineering (curating everything entering the attention window at runtime).
- Implement multi-turn Context Compaction (rolling summaries + pinned facts + sliding window) without silent state amnesia.
- Structure prompt prefixes cleanly to maximize Prefix / Prompt Caching hit rates (cutting TTFT and input token costs by up to 75–90%).

## 02 From Prompt Crafting to Context Engineering

In real FDE engagements, the first 10× quality leap rarely comes from swapping models—it comes from systematically engineering **what fills the context window on every turn**. Prompt Engineering optimizes wording; **Context Engineering** architects the dynamic pipeline of system policy, user memory, tool schemas, retrieved facts, and compressed conversation history.

| Context Component | Order in Prefix | Mutates Per Turn? | Prompt Caching Impact |
| --- | --- | --- | --- |
| System Policy & Safety Rules | 1 (Top) | Static across all users | 100% cache hit |
| Tool & MCP JSON Schemas | 2 | Static per agent version | 100% cache hit |
| Long-lived Domain Glossary / Few-Shot Examples | 3 | Static per tenant | High tenant-level cache hit |
| Rolling Compacted Session Memory | 4 | Append / periodic compact | Partial prefix match |
| Retrieved Chunks & Latest User Message | 5 (Bottom) | Dynamic every turn | Cache miss (minimal suffix tokens) |

## 03 Prompt Caching: Never Bust Your Own Prefix Cache

Providers compute prompt cache hits via exact longest-matching token prefixes from byte zero. Placing a dynamic `Current timestamp: 2026-11-27T06:35:00Z` or unsorted tool definitions at line 1 of your system prompt **invalidates 100% of KV prefix caching** on every single API call.

**FDE Golden Rule for Prompt Layout:** Put static instructions, canonical sorted tool definitions, and tenant reference corpora strictly first; push timestamps, request IDs, retrieved evidence, and the live user turn to the very bottom inside explicit XML boundaries (`<retrieved_context>...</retrieved_context>`).

## 04 Context Compaction Without Losing Critical Constraints

Long customer debugging sessions or multi-hour coding runs rapidly saturate context budgets, triggering higher latency, cost inflation, and Lost-in-the-Middle drift. **Context Compaction** summarizes older turns while preserving verifiable state invariants:

```python
from dataclasses import dataclass, field
from typing import List

@dataclass
class ContextManager:
    system_prompt: str
    pinned_facts: List[str] = field(default_factory=list)
    history: List[dict] = field(default_factory=list)
    compacted_summary: str = ""
    max_raw_turns: int = 6

    def add_turn(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_raw_turns * 2:
            self._compact_oldest()

    def _compact_oldest(self) -> None:
        # Summarize older slice deterministically or via fast SLM call
        evicted = self.history[:-4]
        self.history = self.history[-4:]
        bullet_lines = [f"- {m['role']}: {m['content'][:120]}" for m in evicted]
        addition = "\n".join(bullet_lines)
        self.compacted_summary = (self.compacted_summary + "\n" + addition).strip()[-2000:]

    def render_messages(self, live_context_xml: str, user_query: str) -> List[dict]:
        # Static prefix first for KV cache hit!
        msgs = [{"role": "system", "content": self.system_prompt}]
        if self.pinned_facts or self.compacted_summary:
            mem = "\n"
            if self.pinned_facts:
                mem += "" + "; ".join(self.pinned_facts) + "\n"
            if self.compacted_summary:
                mem += f"{self.compacted_summary}\n"
            mem += ""
            msgs.append({"role": "user", "content": mem})
        msgs.extend(self.history)
        msgs.append({"role": "user", "content": f"{live_context_xml}\n{user_query}"})
        return msgs

```

## 05 Hands-On Lab (`phase-02-context-rag/step-04-context-engineering/`)

Implement `step04_context_engine.py` with deterministic prompt-cache prefix validation: build a helper that checks byte-prefix stability across 20 simulated multi-turn runs (asserting zero timestamps or random IDs leak into the static prefix), enforces structured Pydantic citations with explicit `ABSTAIN` behavior, and exercises multi-turn context compaction while retaining pinned constraints (e.g., SLA limits, user locale, budget cap).

## 06 Key Takeaways

- Prompt caching ROI depends entirely on ordering invariant content at the prefix top and dynamic evidence at the bottom.
- XML tags clearly separate trusted instructions from untrusted retrieved text or user inputs.
- Context compaction keeps multi-hour workflows crisp by pinning hard facts and summarizing old turns cleanly.

## 07 Included GitHub Lesson Pages & Videos (9)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [How does Prompt Engineering work?](https://outcomeschool.com/blog/prompt-engineering) | Lesson Article |
| 02 | [How does the System Prompt work?](https://outcomeschool.com/blog/system-prompt) | Lesson Article |
| 03 | [How does In-Context Learning work?](https://outcomeschool.com/blog/in-context-learning) | Lesson Article |
| 04 | [How does Chain-of-Thought (CoT) Prompting work?](https://outcomeschool.com/blog/how-does-chain-of-thought-prompting-work) | Lesson Article |
| 05 | [How does Prompt Chaining work?](https://outcomeschool.com/blog/how-does-prompt-chaining-work) | Lesson Article |
| 06 | [How does Tree of Thoughts work?](https://outcomeschool.com/blog/how-does-tree-of-thoughts-work) | Lesson Article |
| 07 | [What is Context Engineering?](https://outcomeschool.com/blog/context-engineering) | Lesson Article |
| 08 | [How does Context Compaction work?](https://outcomeschool.com/blog/how-does-context-compaction-work) | Lesson Article |
| 09 | [How does Prompt Caching work?](https://outcomeschool.com/blog/how-does-prompt-caching-work) | Lesson Article |
