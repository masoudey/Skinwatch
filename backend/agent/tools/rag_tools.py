from backend.agent.rag import retriever

def search(query: str, limit: int = 3):
    return retriever.search_guidelines(query, limit=limit)
