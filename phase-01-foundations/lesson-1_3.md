_Forward Deployed Engineer · Phase 1 · Step 2_

  # 1.3 Step 2: How LLMs Work Under the Hood (23 Core Lessons)

  > Explain internal mechanics accurately to customers: Autoregressive Pretraining, BPE Tokenization, Embeddings, Cosine Similarity, Self-Attention, Sampling, Logprobs, Streaming, Lost-in-the-Middle & Hallucinations.

  

  
  

## 01 Learning Objectives

- Explain Generative AI, autoregressive next-token prediction, self-supervised pretraining, and Transformer architecture evolution.
- Analyze BPE tokenization edge cases, vector embeddings, and Cosine Similarity scoring.
- Control Greedy vs Beam Search, Temperature, Top-k, Top-p, Stop Tokens, Logprobs, and SSE Token Streaming deliberately.
- Diagnose Context Window bottlenecks, Lost-in-the-Middle decay, and token-level root causes of hallucinations.

## 02 Pretraining, BPE Tokenization, Embeddings & Transformer Self-Attention

Autoregressive LLMs predict one subword token at a time conditioned on all preceding tokens (`P(t_i | t_1 ... t_{i-1})`). Before attention runs, text splits via **Byte Pair Encoding (BPE)** into subword IDs, which map into dense vectors refined across stacked **Causal Self-Attention** + MLP blocks.

> **Diagram:** Transformer Inference Architecture · Tokenization to Next-Token Logits (see visual diagram in LMS / Course Materials)

## 03 Decoding Controls: Greedy, Beam, Temperature, Top-k/Top-p, Stop Tokens & Logprobs

```python
import numpy as np

def sample_token(logits: np.ndarray, temperature: float = 0.0, top_k: int = 0, top_p: float = 0.9) -> tuple[int, float]:
    if temperature  0 and top_k < len(work):
        thresh = np.partition(work, -top_k)[-top_k]
        work = np.where(work < thresh, -1e9, work)
    probs = np.exp(work - np.max(work))
    probs /= probs.sum()
    order = np.argsort(probs)[::-1]
    cum = np.cumsum(probs[order])
    cutoff = int(np.searchsorted(cum, top_p)) + 1
    keep = order[:cutoff]
    renorm = probs[keep] / probs[keep].sum()
    chosen = int(np.random.choice(keep, p=renorm))
    return chosen, float(np.log(probs[chosen] + 1e-12))

```

## 04 Context Window Limits, Lost-in-the-Middle & Token-Level Hallucinations

Key facts every FDE communicates during executive reviews: (1) Context windows hit quadratic prefill compute and linear KV-cache memory pressure; (2) **Lost-in-the-Middle** degrades attention recall in middle document positions; (3) Hallucinations happen because pretraining rewards fluent probabilistic continuation even when parametric knowledge is absent and grounding context lacks explicit abstention constraints.

## 05 Hands-On Lab (`phase-01-foundations/step-02-how-llms-work/`)

Implement `step02_llm_internals.py` measuring BPE inflation across prose vs JSON vs IDs, validating Top-k + Top-p nucleus sampling + stop-token termination, computing linear logprob confidence margins, and plotting Lost-in-the-Middle recall drop across context positions.

## 06 Key Takeaways

- Tokenization dictates API billing, multilingual cost inflation, and structured output edge cases.
- Logprobs + Temperature=0 + Stop sequences bring deterministic reliability to classification & JSON tool steps.
- Streaming SSE shrinks perceived wait latency even on slow reasoning generations.

## 07 Included GitHub Lesson Pages & Videos (23)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [What is Generative AI?](https://outcomeschool.com/blog/what-is-generative-ai) | Lesson Article |
| 02 | [How does an LLM work?](https://outcomeschool.com/blog/large-language-model-llm) | Lesson Article |
| 03 | [What are Autoregressive Models?](https://outcomeschool.com/blog/autoregressive-models) | Lesson Article |
| 04 | [How does Pretraining work?](https://outcomeschool.com/blog/llm-pretraining) | Lesson Article |
| 05 | [Tokenization in LLMs](https://outcomeschool.com/blog/tokenization-in-llms) | Lesson Article |
| 06 | [Tokenization in Large Language Models (LLMs)](https://www.youtube.com/watch?v=sK2s9I84EVI) | YouTube Video |
| 07 | [What is Byte Pair Encoding (BPE) in LLMs?](https://outcomeschool.com/blog/bpe-in-llms) | Lesson Article |
| 08 | [What are Embeddings?](https://outcomeschool.com/blog/what-are-embeddings) | Lesson Article |
| 09 | [Embeddings in Machine Learning](https://www.youtube.com/watch?v=LedXW6xl21s) | YouTube Video |
| 10 | [How does Cosine Similarity work?](https://outcomeschool.com/blog/cosine-similarity) | Lesson Article |
| 11 | [How Does the Transformer Architecture Work?](https://outcomeschool.com/blog/decoding-transformer-architecture) | Lesson Article |
| 12 | [What is Self Attention in Transformers?](https://outcomeschool.com/blog/self-attention-in-transformers) | Lesson Article |
| 13 | [Evolution of LLM Architecture](https://outcomeschool.com/blog/evolution-of-llm-architecture) | Lesson Article |
| 14 | [How do Greedy Decoding and Beam Search differ?](https://outcomeschool.com/blog/greedy-decoding-vs-beam-search) | Lesson Article |
| 15 | [How does Temperature control LLM output?](https://outcomeschool.com/blog/how-does-temperature-control-llm-output) | Lesson Article |
| 16 | [How do Top-k and Top-p Sampling work?](https://outcomeschool.com/blog/how-do-top-k-and-top-p-sampling-work) | Lesson Article |
| 17 | [Stop Tokens in LLMs](https://outcomeschool.com/blog/stop-tokens-in-llms) | Lesson Article |
| 18 | [What are Log Probabilities (Logprobs) in LLMs?](https://outcomeschool.com/blog/logprobs-in-llms) | Lesson Article |
| 19 | [How does Token Streaming work?](https://outcomeschool.com/blog/how-does-token-streaming-work) | Lesson Article |
| 20 | [How does the Context Window work?](https://outcomeschool.com/blog/context-window) | Lesson Article |
| 21 | [Why is the context window limited in LLMs?](https://www.youtube.com/watch?v=CGIhxIaOg3M) | YouTube Video |
| 22 | [What is the Lost in the Middle Problem in LLMs?](https://outcomeschool.com/blog/lost-in-the-middle-problem-in-llms) | Lesson Article |
| 23 | [Why Do LLMs Hallucinate? The Token-Level Explanation](https://outcomeschool.com/blog/why-do-llms-hallucinate-the-token-level-explanation) | Lesson Article |
