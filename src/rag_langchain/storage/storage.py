import hashlib
from rag_langchain.storage.db_config import get_collection
from langchain_core.documents import Document

def save_embeddings(
    chunks: list[Document],
    embeddings: list[list[float]],
) -> int:
    """
    将文本、向量和元数据保存到 ChromaDB。

    Args:
        chunks: 切分后的 Document 列表。
        embeddings: 对应的文本向量。

    Returns:
        int: 本次写入的 Chunk 数量。
    """

    # 1. 检查数据数量
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"数据数量不匹配："
            f"chunks={len(chunks)}, "
            f"embeddings={len(embeddings)}"
        )

    if not chunks:
        return 0

    # 2. 检查向量维度
    dimension = len(embeddings[0])

    if dimension == 0:
        raise ValueError("Embedding 向量不能为空")

    if any(len(vector) != dimension for vector in embeddings):
        raise ValueError("Embedding 向量维度不一致")

    # 3. 提取原始文本
    documents = [
        chunk.page_content
        for chunk in chunks
    ]

    # 4. 提取元数据
    metadatas = [
        {
            key: value
            for key, value in chunk.metadata.items()
            if isinstance(value, (str, int, float, bool))
        }
        for chunk in chunks
    ]

    # 5. 生成稳定的唯一 ID
    ids = []

    for index, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")

        content = (
            f"{source}:{index}:{chunk.page_content}"
        )

        chunk_id = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    # 6. 获取 Collection
    collection = get_collection()

    # 7. 批量写入向量数据库
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunks)
