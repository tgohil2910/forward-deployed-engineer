_Forward Deployed Engineer · Phase 3 · Step 6B_

  # 3.2 Step 6B: Agent Memory, MCP, Agent Skills & Multi-Agent Patterns

  > Scale agent architectures with persistent episodic/semantic memory, standardized MCP tool servers, reusable Agent Skills, Supervisor-Worker teams, Browser, Computer-Use & Deep Research agents.

  

  
  

## 01 Learning Objectives

- Architect three-tier Agent Memory (working context, episodic past runs, and semantic user/org facts).
- Build and expose a Model Context Protocol (MCP) tool server vs. custom glue code.
- Package domain SOPs cleanly as modular Agent Skills loaded on demand to save system-prompt tokens.
- Design Multi-Agent coordination (Supervisor, Handoff, Debate) alongside Computer-Use, Browser, and Deep Research agents.

## 02 Short-Term vs. Long-Term Agent Memory

Stateless chatbots forget customer preferences the moment a session closes. Production FDE systems split memory into three orthogonal layers:

  - **Working Memory:** Current thread messages + scratchpad state inside the context window.

  - **Episodic Memory:** Summaries of past interactions ("Last Tuesday user switched SLA tier to Enterprise") retrieved by time + relevance.

  - **Semantic / Procedural Memory:** Structured facts & learned workflows ("Always export Jira tables with ISO dates for Finance") stored in DB/vector stores and written selectively by an async memory extractor.

## 03 MCP (Model Context Protocol) & Modular Agent Skills

Before MCP, N models connecting to M tools required `N × M` bespoke integrations. **MCP** decouples agents from tools using a standardized JSON-RPC protocol exposing **Tools** (actions), **Resources** (read-only URIs), and **Prompts**.

**Agent Skills** solve prompt bloat: instead of stuffing 15,000 tokens of domain playbooks into every turn, keep a lightweight catalog (skill name + 1-line description) in the system prompt and dynamically load full Markdown SOPs and helper scripts only when the task activates that skill.

```python
from dataclasses import dataclass
from typing import Callable, Dict

@dataclass
class MCPTool:
    name: str
    description: str
    input_schema: dict
    handler: Callable

class InMemoryMCPServer:
    def __init__(self, server_name: str):
        self.server_name = server_name
        self.tools: Dict[str, MCPTool] = {}

    def register(self, tool: MCPTool) -> None:
        self.tools[tool.name] = tool

    def list_tools(self) -> list:
        return [
            {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
            for t in self.tools.values()
        ]

    def call_tool(self, name: str, arguments: dict) -> dict:
        if name not in self.tools:
            return {"isError": True, "content": f"Unknown tool: {name}"}
        result = self.tools[name].handler(**arguments)
        return {"isError": False, "content": result}

```

## 04 Multi-Agent Orchestration & Specialized Agent Archetypes

| Agent Class | Core Capability | Primary FDE Engineering Challenge |
| --- | --- | --- |
| Multi-Agent (Supervisor / Handoff) | Splits specialized context across Researcher, Coder, and Reviewer workers | Context serialization overhead, blame attribution & compounding latency |
| Browser / Computer-Use Agent | Reads DOM/Accessibility trees or clicks pixels in headless browsers / VMs | Dynamic UI flakiness, prompt injections embedded on external web pages, sandbox isolation |
| Deep Research Agent | Plans multi-query search trees, scrapes sources, cross-checks claims, compiles cited briefs | Preventing premature termination vs. runaway search loops; strict source grounding |

**FDE Rule on Multi-Agent Systems:** Start with a single well-tooled agent. Promote to multi-agent only when distinct sub-tasks demand isolated system prompts, different security privileges, or parallel research branches.

## 05 Hands-On Lab (`phase-03-agents-tools/step-06b-memory-mcp-multiagent/`)

Implement `step06b_mcp_memory.py` featuring an `InMemoryMCPServer` exposing read-only CRM lookup tools, an episodic/semantic memory store that persists user preferences across sessions, and an on-demand Skill Loader that injects SOP instructions only when requested.

## 06 Key Takeaways

- Split agent memory cleanly into working, episodic, and semantic stores instead of cramming raw chat logs forever.
- MCP standardizes tool/resource integration across clients; Agent Skills prevent prompt bloat via progressive disclosure.
- Use single agents by default; introduce multi-agent routing only when context isolation or specialization yields measurable gains.

## 07 Included GitHub Lesson Pages & Videos (12)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [How does AI Agent Memory work?](https://outcomeschool.com/blog/ai-agent-memory) | Lesson Article |
| 02 | [How does ChatGPT remember you?](https://outcomeschool.com/blog/how-does-chatgpt-remember-you) | Lesson Article |
| 03 | [What is MCP (Model Context Protocol)?](https://outcomeschool.com/blog/what-is-mcp-model-context-protocol) | Lesson Article |
| 04 | [What are Agent Skills?](https://outcomeschool.com/blog/what-are-agent-skills) | Lesson Article |
| 05 | [What is OKF (Open Knowledge Format)?](https://outcomeschool.com/blog/what-is-okf-open-knowledge-format) | Lesson Article |
| 06 | [What are Multi-Agent Systems?](https://outcomeschool.com/blog/multi-agent-systems) | Lesson Article |
| 07 | [What are AI SubAgents?](https://outcomeschool.com/blog/ai-subagents) | Lesson Article |
| 08 | [How AI Agents Communicate](https://outcomeschool.com/blog/how-ai-agents-communicate) | Lesson Article |
| 09 | [What is AI Orchestration?](https://outcomeschool.com/blog/ai-orchestration) | Lesson Article |
| 10 | [How do Computer-Use Agents work?](https://outcomeschool.com/blog/how-do-computer-use-agents-work) | Lesson Article |
| 11 | [How do Browser Agents work?](https://outcomeschool.com/blog/how-do-browser-agents-work) | Lesson Article |
| 12 | [How does a deep research agent work?](https://outcomeschool.com/blog/deep-research-agent) | Lesson Article |
