# LangGraph + LangChain

This project uses LangGraph for orchestration and keeps LangChain usage optional.

- LangGraph defines the step-by-step workflow in `backend/agent/graph`.
- LangChain adapters live under `backend/agent/lc` and are thin wrappers over core logic.

Recommended flow
1. Graph nodes call core services (NLU, RAG, guardrails, tools).
2. Optional LangChain chains reuse the same core retriever and policies.
3. Avoid duplicating business logic in LangChain wrappers.
