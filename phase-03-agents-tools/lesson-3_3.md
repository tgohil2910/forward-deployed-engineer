_Forward Deployed Engineer · Phase 3 · Step 7_

  # 3.3 Step 7: Harness, Loop & Graph Engineering (LangChain, LangGraph & Coding Agents)

  > Engineer durable agent execution harnesses with typed graph state, deterministic edges, checkpoint persistence, and real-world Coding Agent patterns.

  

  
  

## 01 Learning Objectives

- Separate the intelligence (LLM) from the Agent Harness (state management, retries, tool sandboxing, checkpointing, and circuit breakers).
- Model cyclical agent workflows cleanly as typed state graphs (Nodes, Conditional Edges, Reducers) in LangGraph style.
- Examine how production Coding Agents combine file-tree search, LSP/AST context, sandbox test execution, and edit-verify loops.

## 02 Why the Agent Harness Matters More Than Model Swaps

Benchmarks repeatedly show that identical frontier models score vastly higher—or fail completely—depending on the **Agent Harness** wrapping them. An Agent Harness is the deterministic outer runtime controlling context assembly, tool timeout/retry policies, file diffs, error recovery hints, and state persistence.

  - **Loop Engineering:** Inject structured error feedback when a tool fails ("SQL syntax error at line 3; inspect table schema with `describe_table`") rather than crashing or letting the model repeat identical bad calls.

  - **Checkpointing & Time-Travel:** Persist graph state after every node transition so interrupted customer workflows (or HITL pauses) resume cleanly without re-paying earlier LLM calls.

## 03 Graph Engineering with Typed State (LangGraph Pattern)

Chains (`A → B → C`) are acyclic and brittle whenever verification fails. Cyclic State Graphs let an FDE wire deterministic routing alongside autonomous loops:

> **Diagram:** Cyclical State Graph Pattern (LangGraph) · Bounded Verify-and-Retry Loop (see visual diagram in LMS / Course Materials)

```python
from typing import Callable, Dict, TypedDict

class WorkflowState(TypedDict):
    task: str
    draft: str
    feedback: str
    attempts: int
    passed: bool

class MiniStateGraph:
    def __init__(self):
        self.nodes: Dict[str, Callable] = {}
        self.edges: Dict[str, str] = {}
        self.cond_edges: Dict[str, Callable[[WorkflowState], str]] = {}

    def add_node(self, name: str, fn: Callable) -> None:
        self.nodes[name] = fn

    def add_edge(self, src: str, dst: str) -> None:
        self.edges[src] = dst

    def add_conditional_edges(self, src: str, router: Callable[[WorkflowState], str]) -> None:
        self.cond_edges[src] = router

    def invoke(self, state: WorkflowState, entry: str, max_hops: int = 12) -> WorkflowState:
        curr = entry
        hops = 0
        while curr != "__END__" and hops < max_hops:
            state = self.nodes[curr](state)
            curr = self.cond_edges[curr](state) if curr in self.cond_edges else self.edges.get(curr, "__END__")
            hops += 1
        return state

```

## 04 Anatomy of a Coding Agent

Coding agents represent the gold standard of harness engineering for FDEs because software changes are immediately verifiable via compilers and test suites:

  - **Grounding Before Editing:** Search symbols (`rg`), read exact relevant line ranges, check tests before touching code.

  - **Sandboxed Execution:** Run commands inside isolated containers with strict resource/network boundaries.

  - **Edit → Test → Fix Loop:** Feed exact pytest/compiler tracebacks back into state until green or retry budget expires.

## 05 Hands-On Lab (`phase-03-agents-tools/step-07-harness-langgraph/`)

Implement `step07_langgraph_harness.py` using `MiniStateGraph` to wire a 3-node SQL-generating agent (`generate_sql` → `validate_in_sqlite` → conditional retry/exit) with checkpoint snapshots saved on each node transition and unit tests verifying automatic recovery from a syntax error.

## 06 Key Takeaways

- Model swaps yield incremental gains; better agent harnesses unlock step-change reliability.
- Typed state graphs give FDEs deterministic control flow around cyclical verification loops and HITL pauses.
- The tight Edit-Verify-Feedback loop makes coding and data-transformation agents uniquely dependable.

## 07 Included GitHub Lesson Pages & Videos (7)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [What is Harness Engineering?](https://outcomeschool.com/blog/harness-engineering-in-ai) | Lesson Article |
| 02 | [What is Loop Engineering?](https://outcomeschool.com/blog/what-is-loop-engineering) | Lesson Article |
| 03 | [What is Graph Engineering?](https://outcomeschool.com/blog/what-is-graph-engineering) | Lesson Article |
| 04 | [How does LangChain work?](https://outcomeschool.com/blog/how-does-langchain-work) | Lesson Article |
| 05 | [How does LangGraph work?](https://outcomeschool.com/blog/how-does-langgraph-work) | Lesson Article |
| 06 | [How does Claude Code work?](https://outcomeschool.com/blog/how-does-claude-code-work) | Lesson Article |
| 07 | [How does Cursor work?](https://outcomeschool.com/blog/how-does-cursor-work) | Lesson Article |
