# Full Llama + RAG + DPO Pipeline (stronger than LoRA)

This repo already supports adapters and RAG; use this flow when you want a fully fine-tuned Llama with RAG grounding and optional DPO alignment. Requires substantial GPU resources (full SFT/DPO).

## Steps

1) **Clean + chunk corpus** (e.g., `knowledge/sources/dermatology_guides/` or your medical KB):

Local LoRA example (Mac):
```bash
python -m ml.training.llm.sft_full_finetune --data data/sft.jsonl --output models/llama_sft_lora --mode local
```
```bash
python -m ml.training.llm.clean_and_chunk --raw-dir knowledge/sources/dermatology_guides --out-dir data/knowledge_base_clean
```

2) **Create SFT dataset** from trusted Q/A + chunks (grounded style):
```bash
python -m ml.training.llm.make_sft_from_docs --clean-dir data/knowledge_base_clean --seed-qa data/seed_qa.json --out data/sft.jsonl
```

3) **Full SFT fine-tune** (all weights) on Llama:
```bash
python -m ml.training.llm.sft_full_finetune \
  --data data/sft.jsonl \
  --base meta-llama/Meta-Llama-3.1-8B-Instruct \
  --output models/llama_sft_full \
  --mode cloud \
  --max-seq-len 2048
```
_Use QLoRA if VRAM is limited._

4) **Optional DPO alignment** to prefer grounded answers:
```bash
python -m ml.training.llm.make_dpo_pairs --candidates data/dpo_candidates.jsonl --out data/dpo.jsonl
python -m ml.training.llm.dpo_train \
  --data data/dpo.jsonl \
  --base models/llama_sft_full \
  --output models/llama_dpo \
  --mode cloud \
  --max-length 2048
```

5) **Ingest guidelines into Postgres/pgvector** for RAG:
```bash
python -m knowledge.ingest.ingest_docs --guideline-dir knowledge/sources/dermatology_guides
```

6) **Serve with vLLM/TGI** pointing to `models/llama_sft_full` or `models/llama_dpo`, and set `LLM_URL` to your serving endpoint.

7) **RAG inference**: use pgvector-backed `guideline_chunks` at runtime; compose prompt with patient facts, NLU payload, ASR/image summaries, retrieved chunks, and sources.

## Dependencies
- Enable `.[ml]` extras (includes `trl`, `transformers`, `datasets`, `sentence-transformers`, etc.).
- GPU recommended for SFT/DPO; CPU is fine for preprocessing and ingestion into pgvector.

## Notes
- Keep datasets de-identified and medically vetted.
- Validate outputs with existing guardrails; NLU entities can inform prompt/context.
- If you cannot run full SFT, fall back to LoRA/QLoRA with the same SFT data. 
