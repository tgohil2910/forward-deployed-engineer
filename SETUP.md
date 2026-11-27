_Forward Deployed Engineer · Environment & Tooling_

  # FDE Workstation, SDK & Local Stack Setup

  > Configure a reproducible Python 3.12+ AI engineering workbench with fast vector search, local inference via Ollama/vLLM, OpenTelemetry tracing, and pytest verification.

  

  
  
    
      
## 01 Core Python & uv Toolchain

      
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir fde-labs && cd fde-labs
uv venv --python 3.12 && source .venv/bin/activate
uv pip install numpy pydantic pytest httpx tiktoken opentelemetry-api

```

    

    
      
## 02 Local Inference & Vector Store

      For zero-cost local prototyping across Phases 1–5, pull a quantized 8B instruct model and lightweight embedding weights in Ollama alongside local Qdrant via Docker:

      
```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant:latest
ollama pull llama3.1:8b-instruct-q4_K_M
ollama pull nomic-embed-text

```

    

    
      
## 03 API Key & Privacy Hygiene

      Never hardcode customer tokens or proprietary docs into prompts or Git history. Store secrets strictly inside git-ignored `.env` files and mask PII before tracing.
