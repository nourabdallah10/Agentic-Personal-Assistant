"""Pinecone-backed retrieval tool for the ReAct agent."""

from langchain_core.tools import tool

from rag.pinecone_knowledge import similarity_search


@tool
def search_knowledge_base(query: str) -> str:
    """Searches the internal knowledge base for technical info and documentation.

    Use this when you need to find information from uploaded PDF documents.
    """
    print(f'🔍 Agent is searching Pinecone for: "{query}"')

    chunks = similarity_search(query, k=10)
    for i, text in enumerate(chunks):
        print(f"Result {i + 1}:", text[:200])

    if not chunks:
        return "No relevant information found in the knowledge base."

    return "\n\n---\n\n".join(chunks)
