
from langchain_core.documents import Document
from rag_langchain.crud import chroma


def retrieve_documents(query: str, k: int = 4) -> list[tuple[Document, float]]:
    """根据用户问题召回相关文档。"""
    
    return chroma.similarity_search(chroma.get_vector_store(), query, k)
