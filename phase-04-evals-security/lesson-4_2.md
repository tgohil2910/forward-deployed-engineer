_Forward Deployed Engineer · Phase 4 · Step 8B_

  # 4.2 Step 8B: Production AI Observability (Traces, Spans, Tokens & Metrics)

  > Eliminate silent production failures: instrument hierarchical OpenTelemetry Traces and Spans across retrieval, reranking, LLM generations, and MCP tool calls.

  

  
  

## 01 Learning Objectives

- Instrument AI pipelines using standardized Trace &rarr; Span trees (Retrieval Span, Rerank Span, LLM Generation Span, Tool Execution Span).
- Capture critical operational telemetry: TTFT, TPOT, cache read/write tokens, estimated cost per user outcome, and error taxonomy.
- Close the online-to-offline flywheel by converting failed production traces directly into regression eval test cases.

## 02 Traces, Spans & Metrics for Non-Deterministic Systems

Standard APM logs (`HTTP 200 OK in 3.2s`) are blind for AI applications: an API can return HTTP 200 while leaking PII, timing out a tool internally, or burning $0.45 on a 12-step loop. Full **AI Observability** records a hierarchical causal tree per request:

> **Diagram:** Hierarchical OpenTelemetry Trace & Span Waterfall · Trace `req_91a4` (1,420ms · $0.0042) (see visual diagram in LMS / Course Materials)

```python
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List

@dataclass
class Span:
    name: str
    start_ms: float
    duration_ms: float = 0.0
    attrs: Dict[str, Any] = field(default_factory=dict)

class TraceRecorder:
    def __init__(self, tenant: str):
        self.trace_id = str(uuid.uuid4())[:8]
        self.tenant = tenant
        self.spans: List[Span] = []

    @contextmanager
    def span(self, name: str, **attrs):
        s = Span(name=name, start_ms=time.perf_counter() * 1000, attrs=dict(attrs))
        try:
            yield s
        finally:
            s.duration_ms = round(time.perf_counter() * 1000 - s.start_ms, 2)
            self.spans.append(s)

    def summary(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "tenant": self.tenant,
            "total_ms": round(sum(s.duration_ms for s in self.spans), 2),
            "spans": [{"name": s.name, "ms": s.duration_ms, "attrs": s.attrs} for s in self.spans],
        }

```

## 03 The Production Data Flywheel

Every thumbs-down feedback signal, HITL override, or fallback trigger in production is gold for FDE iteration. Tag anomalous traces automatically (e.g., high latency > 4s, empty retrieval hits, schema retry triggered), anonymize PII, and export them directly into next sprint's golden eval set.

## 04 Hands-On Lab (`phase-04-evals-security/step-08b-observability/`)

Implement `step08b_otel_tracing.py` wrapping an end-to-end RAG + Tool pipeline inside `TraceRecorder` spans, calculating per-tenant cost attribution, cache hit savings, p95 TTFT, and exporting failed traces cleanly to JSONL regression fixtures.

## 05 Key Takeaways

- HTTP 200 hides AI failure modes; hierarchical Traces and Spans pinpoint retrieval, tool, or generation bottlenecks.
- Always log TTFT, cached vs uncached input tokens, output tokens, and tool errors separately.
- Turn production edge-case failures directly into permanent regression test fixtures.

## 06 Included GitHub Lesson Pages & Videos (1)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [What is AI Agent Observability? Traces, Spans, and Metrics Explained](https://outcomeschool.com/blog/ai-agent-observability) | Lesson Article |
