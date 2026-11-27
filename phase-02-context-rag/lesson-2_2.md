_Forward Deployed Engineer · Phase 2 · Step 5A_

  # 2.2 Step 5A: Enterprise RAG Pipelines (OCR, Chunking, Vector DBs, ANN & BM25)

  > Build customer-ready retrieval foundations: ingest messy enterprise PDFs with OCR/layout awareness, choose chunking topologies, understand ANN indexes, and combine Vector + BM25.

  

  
  

## 01 Learning Objectives

- Design clean document ingestion pipelines handling multi-column PDFs, tables, and OCR fallback without destroying structural hierarchy.
- Compare fixed-size, recursive, markdown-header, and semantic chunking strategies with overlap and metadata ACL tagging.
- Explain Approximate Nearest Neighbor (ANN) graph indexing (HNSW vs IVF) and why pure dense search fails on exact IDs, SKUs, and error codes.
- Implement BM25 lexical scoring alongside dense vector search in Python.

## 02 Garbage In, Garbage Out: OCR & Document Parsing

Most production RAG failures happen long before embedding models or prompts run—they happen during ingestion. Real enterprise archives contain scanned PDFs, merged financial tables, headers/footers repeated on every page, and slide decks.

  - **Native Extraction vs OCR vs VLM:** Check if PDF text spans exist cleanly first; fall back to layout-aware OCR (PaddleOCR / Tesseract / Surya) or VLM table-to-Markdown conversion when bounding boxes overlap or text density drops.

  - **Preserve Structural Metadata:** Store `doc_id`, `section_path`, `page_number`, `updated_at`, and **ACL tenant/group roles** on every chunk so search enforces permissions pre-retrieval—never post-generation!

## 03 Chunking Strategies & Size Trade-Offs

| Strategy | How It Splits | Strengths | Best Customer Use Case |
| --- | --- | --- | --- |
| Fixed / Recursive Character | Splits on paragraphs, sentences, tokens with overlap | Predictable chunk sizes, simple & fast | Clean prose manuals, blogs, support articles |
| Structure / Header-Aware | Respects Markdown H1/H2/H3, AST functions, HTML tables | Keeps logical concepts & code blocks intact | API docs, engineering wikis, source repos |
| Parent-Child (Small-to-Big) | Indexes small 200-token child chunks; returns full 1,000-token parent to LLM | High search precision + rich generation context | Enterprise policies, legal clauses, RFCs |

## 04 Vector Databases, ANN (HNSW) & Why Dense Vectors Need BM25

Exact k-NN across 50 million embeddings requires scanning every vector linearly—far too slow. Vector databases (Qdrant, pgvector, Milvus, Weaviate) use **Approximate Nearest Neighbor (ANN)** indexes such as **HNSW (Hierarchical Navigable Small World)**: multi-layer proximity graphs delivering ~98%+ recall in single-digit milliseconds.

However, dense embeddings compress meaning softly and regularly miss exact tokens: part numbers (`ERR_NVME_0x4F`), legal clause numbers (`Section 14.2(b)`), or rare acronyms. **BM25 (Best Matching 25)** provides exact term-frequency / inverse-document-frequency (TF-IDF with length saturation) precision:

```python
import math
import re
from collections import Counter
from typing import List

def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())

class MiniBM25:
    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.toks = [tokenize(d) for d in docs]
        self.doc_lens = [len(t) for t in self.toks]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.N = len(docs)
        self.df = Counter()
        self.tf = []
        for t in self.toks:
            c = Counter(t)
            self.tf.append(c)
            for term in c:
                self.df[term] += 1

    def score(self, query: str) -> List[float]:
        q_terms = tokenize(query)
        scores = [0.0] * self.N
        for term in q_terms:
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
            for i in range(self.N):
                f = self.tf[i].get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avgdl)
                scores[i] += idf * (f * (self.k1 + 1)) / denom
        return scores

```

## 05 Hands-On Lab (`phase-02-context-rag/step-05a-rag-core/`)

Write `step05a_ingestion_bm25.py` to implement a parent-child markdown chunker (attaching section headers + ACL group tags) and verify that your `MiniBM25` ranker retrieves exact SKU codes (`SKU-9941-B`) in Top-1 even when semantic cosine rankings fail.

## 06 Key Takeaways

- ACL filtering belongs inside the vector/lexical index metadata filter before chunks ever reach the prompt.
- HNSW delivers millisecond ANN search at scale, while Parent-Child chunking decouples search granularity from synthesis window size.
- Dense embeddings + BM25 cover complementary blind spots: semantic paraphrase vs. exact identifiers.

## 07 Included GitHub Lesson Pages & Videos (12)

Direct lesson pages, technical deep-dives, and videos from `amitshekhariitbhu/forward-deployed-engineer-roadmap`:

| # | Lesson Page / Resource | Format |
| --- | --- | --- |
| 01 | [AI Engineering Explained: LLM, RAG, MCP, Agent, Fine-Tuning, Quantization](https://www.youtube.com/watch?v=lnfWvX66FUk) | YouTube Video |
| 02 | [How does RAG work?](https://outcomeschool.com/blog/retrieval-augmented-generation-rag) | Lesson Article |
| 03 | [How does an embedding model work?](https://outcomeschool.com/blog/embedding-model) | Lesson Article |
| 04 | [How does a Vector Database work?](https://outcomeschool.com/blog/how-does-a-vector-database-work) | Lesson Article |
| 05 | [How does Approximate Nearest Neighbor (ANN) Search work?](https://outcomeschool.com/blog/how-does-approximate-nearest-neighbor-ann-search-work) | Lesson Article |
| 06 | [How does Semantic Search work?](https://outcomeschool.com/blog/how-does-semantic-search-work) | Lesson Article |
| 07 | [How does an Inverted Index work?](https://outcomeschool.com/blog/inverted-index) | Lesson Article |
| 08 | [How does BM25 work?](https://outcomeschool.com/blog/bm25) | Lesson Article |
| 09 | [How do sparse and dense embeddings differ?](https://outcomeschool.com/blog/sparse-vs-dense-embeddings) | Lesson Article |
| 10 | [How does Hybrid Search work?](https://outcomeschool.com/blog/how-does-hybrid-search-work) | Lesson Article |
| 11 | [How does a Reranker work?](https://outcomeschool.com/blog/how-does-a-reranker-work) | Lesson Article |
| 12 | [How does OCR with Deep Learning work?](https://outcomeschool.com/blog/optical-character-recognition-ocr) | Lesson Article |
