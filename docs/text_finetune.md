# Text model (full SFT + DPO) for SkinWatch

MacBook note: defaults target Apple Silicon (small base model, shorter context). Use `--device mps` and keep `--max-seq-len` around 1024 for local runs.

This replaces the old LoRA adapter. Steps:

Local (Mac, LoRA) example:
```bash
python -m ml.training.llm.sft_full_finetune --data data/sft.jsonl --output models/llama_sft_lora --mode local
```

Cloud (full SFT) example:
```bash
python -m ml.training.llm.sft_full_finetune --data data/sft.jsonl --base meta-llama/Meta-Llama-3.1-8B-Instruct --output models/llama_sft_full --mode cloud --max-seq-len 2048
```

1) Clean + chunk guidelines/corpus:
```bash
python -m ml.training.llm.clean_and_chunk --raw-dir knowledge/sources/dermatology_guides --out-dir data/knowledge_base_clean
```
2) Create SFT data (grounded Q/A):
```bash
python -m ml.training.llm.make_sft_from_docs --clean-dir data/knowledge_base_clean --seed-qa data/seed_qa.json --out data/sft.jsonl
```
3) Full SFT (cloud, all weights):
```bash
python -m ml.training.llm.sft_full_finetune --data data/sft.jsonl --base meta-llama/Meta-Llama-3.1-8B-Instruct --output models/llama_sft_full --mode cloud --max-seq-len 2048
```
4) Optional DPO (local LoRA):
```bash
python -m ml.training.llm.dpo_train --data data/dpo.jsonl --base TinyLlama/TinyLlama-1.1B-Chat-v1.0 --adapter models/llama_sft_lora --output models/llama_dpo_lora --mode local
```

4b) Optional DPO (cloud full):
```bash
python -m ml.training.llm.dpo_train --data data/dpo.jsonl --base models/llama_sft_full --output models/llama_dpo --mode cloud --max-length 2048
```
5) Ingest guidelines into pgvector for RAG:
```bash
python -m knowledge.ingest.ingest_docs --guideline-dir knowledge/sources/dermatology_guides
```
6) Serve via vLLM/TGI, set `LLM_URL`/`OPENAI_BASE_URL` + `LLM_MODEL_ID` (e.g., `models/llama_dpo`).

Use the pgvector-backed retrieval at runtime (already wired in `backend/agent/rag/retriever.py`), and the vLLM-compatible client in `backend/agent/tools/interaction_tools.py`.
