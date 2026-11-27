_Forward Deployed Engineer · Phase 2 · Step 5B_

  # 2.3 Step 5B: Production RAG Patterns (Hybrid RRF, Rerankers, Contextual Retrieval, HyDE, ColBERT, GraphRAG & Agentic RAG)

  > Graduate from naive top-5 vector lookup to frontier customer retrieval systems: Hybrid Search, Cross-Encoder Reranking, Contextual Retrieval, HyDE, ColBERT, Semantic Cache, GraphRAG, and Vectorless RAG.

  

  
  

## 01 Learning Objectives

- Fuse BM25 and Dense rankings cleanly via Reciprocal Rank Fusion (RRF) and refine candidates with a Cross-Encoder Reranker.
- Apply Anthropic-style Contextual Retrieval prefixes, HyDE hypothetical documents, and ColBERT late-interaction token matching.
- Know exactly when to add Semantic Caching, Knowledge-Graph RAG (GraphRAG), Agentic RAG loops, or Vectorless tree-index RAG.

## 02 Hybrid Search (RRF) + Cross-Encoder Reranking

Raw BM25 scores and cosine similarities live on incompatible scales, so averaging them breaks easily. **Reciprocal Rank Fusion (RRF)** merges arbitrary ranked lists purely by position: `RRF(d) = Σ 1 / (k + rank_i(d))` (typically `k=60`).

Next, a bi-encoder embeds query and document independently, missing fine word-to-word interactions. Passing the top-50 RRF union through a **Cross-Encoder Reranker** (e.g., BGE-Reranker or Cohere Rerank) reads `[CLS] query [SEP] chunk` jointly and returns the true top-5 to the LLM.

```python
from collections import defaultdict
from typing import Dict, List

def reciprocal_rank_fusion(ranked_lists: List[List[str]], k: int = 60) -> List[tuple[str, float]]:
    scores: Dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

```

## 03 Contextual Retrieval, HyDE & ColBERT Late Interaction

  - **Contextual Retrieval:** Chunking strips crucial context ("The company's revenue grew 12%..." — which company? what year?). Prepending a short LLM-generated situating header to each chunk before embedding & BM25 indexing cuts failed retrievals substantially.

  - **HyDE (Hypothetical Document Embeddings):** Customer questions ("why did pod fail to schedule?") look linguistically different from runbook answers ("Insufficient CPU triggers FailedScheduling events..."). Generate a hypothetical answer first, embed *that*, and search against corpus docs.

  - **ColBERT (Late Interaction):** Instead of squashing an entire chunk into one pooled vector, ColBERT stores per-token embeddings and evaluates fast MaxSim interactions across query tokens—capturing phrase nuance at bi-encoder retrieval speed.

## 04 Semantic Caching, GraphRAG, Agentic RAG & Vectorless RAG

| Advanced Pattern | Architectural Mechanism | When an FDE Deploys It |
| --- | --- | --- |
| Semantic Cache | Embeds incoming query; if similarity >= 0.95 to cached Q&A, returns cached grounded answer in
