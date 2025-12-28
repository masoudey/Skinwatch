from backend.agent.rag import retriever


def search_guidelines(query: str, limit: int = 3):
    return retriever.search_guidelines(query, limit=limit)
