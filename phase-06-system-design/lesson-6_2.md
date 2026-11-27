_Forward Deployed Engineer · Phase 6 · Step 12B_

  # 6.2 Step 12B: LLM Gateways, Model Serving Architecture & Enterprise AI System Design

  > Connect resilient multi-provider infrastructure together: build an AI Gateway handling rate limits, circuit breakers, fallback routing, semantic caching, and zero-downtime scaling.

  

  
  

## 01 Learning Objectives

- Design a unified LLM Gateway enforcing per-tenant TPM/RPM quotas, virtual keys, audit trails, and automatic provider failover.
- Implement Exponential Backoff + Jitter + Circuit Breakers to survive upstream 429/503 provider storms.
- Draw and defend full end-to-end Enterprise AI System Design blueprints under 10K+ QPS load.

## 02 Why Every Enterprise Needs an LLM Gateway

When five product teams call OpenAI, Anthropic, Bedrock, and internal vLLM clusters directly with hardcoded SDK keys, finance loses visibility, outages break every app, and rate limits cascade. An **LLM Gateway** centralizes cross-cutting control:

> **Diagram:** Enterprise LLM Gateway Architecture · Centralized Governance, Caching & Failover (see visual diagram in LMS / Course Materials)

## 03 Resilient Fallback & Circuit Breaker Pattern

```python
import time
from typing import Callable, List

class ProviderCircuitBreaker:
    def __init__(self, failure_threshold: int = 3, reset_seconds: float = 30.0):
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.failures = 0
        self.opened_at = 0.0

    def allow(self) -> bool:
        if self.failures < self.failure_threshold:
            return True
        if time.time() - self.opened_at > self.reset_seconds:
            self.failures = 0
            return True
        return False

    def record_success(self) -> None:
        self.failures = 0

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.time()

def call_with_fallback(providers: List[tuple[str, ProviderCircuitBreaker, Callable]], prompt: str) -> dict:
    for name, cb, fn in providers:
        if not cb.allow():
            continue
        try:
            return {"provider": name, "response": fn(prompt)}
        except Exception:
            cb.record_failure()
    raise RuntimeError("All LLM gateway providers tripped or failed")

```

## 04 Hands-On Lab (`phase-06-system-design/step-12b-llm-gateway-design/`)

Build `step12b_gateway_sim.py` featuring a multi-provider Gateway with per-tenant token-bucket rate limiting, circuit breakers tripping on simulated HTTP 429/503 faults, automatic failover to a secondary region/SLM, and structured billing audit logs.

## 05 Key Takeaways

- Decouple application code from specific model SDKs behind a unified LLM Gateway.
- Circuit breakers + multi-region/provider fallback turn upstream API brownouts into seamless degradations.
- Enforce per-tenant token budgets and audit trails at the gateway edge.

## 06 Included GitHub Lesson Pages & Videos (3)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [AI System Design](https://github.com/amitshekhariitbhu/ai-system-design) | GitHub Guide |
| 02 | [How does Model Serving work?](https://outcomeschool.com/blog/model-serving) | Lesson Article |
| 03 | [How does an LLM Gateway work?](https://outcomeschool.com/blog/llm-gateway) | Lesson Article |
