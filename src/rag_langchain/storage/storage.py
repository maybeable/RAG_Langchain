import hashlib
from langchain_core.documents import Document
from rag_langchain.storage.db_config import get_vector_store


def save_embeddings(
    chunks: list[Document],
) -> int:
    """
    将文本和元数据保存到 ChromaDB。

    Args:
        chunks: 切分后的 Document 列表。
        embedding_function: Embedding 模型对象。

    Returns:
        int: 本次写入的 Chunk 数量。
    """

    # 1. 检查数据
    if not chunks:
        return 0

    # 2. 生成内容驱动的稳定 ID
    # 只对「来源 + 内容」做哈希，不掺入位置索引：
    # 否则改动任一 chunk 都会导致后续所有 ID 漂移，旧数据无法被覆盖而残留。
    ids = []

    for chunk in chunks:

        source = chunk.metadata.get("source", "unknown")

        content = f"{source}:{chunk.page_content}"

        chunk_id = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    # 3. 获取向量数据库
    vector_store = get_vector_store()

    # 4. 批量写入
    vector_store.add_documents(
        documents=chunks,
        ids=ids,
    )

    return len(chunks)