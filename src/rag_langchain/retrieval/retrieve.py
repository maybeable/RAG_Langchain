from langchain_chroma import Chroma
from langchain_core.documents import Document

# 在本次切分创建的内存集合中召回子文档
async def retrieve_documents(
    vector_store: Chroma, query: str, k: int = 10
) -> list[tuple[Document, float]]:
   
    return await vector_store.asimilarity_search_with_score(query=query, k=k)
