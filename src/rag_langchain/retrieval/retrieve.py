
from langchain_core.documents import Document
from rag_langchain.embedding.model import get_vector_store


def retrieve_documents(query: str, k: int = 4,) -> list[tuple[Document, float]]:
    #根据用户问题召回相关文档。

    # 1. 获取向量数据库
    vector_store = get_vector_store()

    # 2. 相似度检索
    results = vector_store.similarity_search_with_score(
        query=query,
        k=k,
    )

    return results
