
from langchain_core.documents import Document
from rag_langchain.storage.db_config import get_vector_store


def retrieve_documents(
    query: str,
    k: int = 4,
) -> list[tuple[Document, float]]:
    """
    根据用户问题召回相关文档。

    Args:
        query: 用户提出的问题。
        k: 召回的文档数量。

    Returns:
        list[tuple[Document, float]]:
            文档及其距离分数。
    """

    # 1. 获取向量数据库
    vector_store = get_vector_store()

    # 2. 相似度检索
    results = vector_store.similarity_search_with_score(
        query=query,
        k=k,
    )

    return results
