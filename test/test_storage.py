import random

from rag_langchain.loader.loader import load_markdown
from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.embedding.embedding import embed_chunks
from rag_langchain.storage.storage import save_embeddings, get_collection


def inspect_collection(collection, sample_size: int = 5):
    """检查 ChromaDB 中的数据完整性。"""

    # 1. 获取数据库总数据量
    total_count = collection.count()

    print("\n========== 数据库基本信息 ==========")
    print("Chunk 总数量:", total_count)

    if total_count == 0:
        print("数据库为空，检查结束。")
        return

    # 2. 获取全部文本和 Metadata
    result = collection.get(
        include=["documents", "metadatas"]
    )

    ids = result["ids"]
    documents = result["documents"]
    metadatas = result["metadatas"]

    # 3. 检查 Embedding
    embedding_result = collection.get(
        limit=5,
        include=["embeddings"]
    )

    embeddings = embedding_result["embeddings"]

    print("\n========== Embedding 检查 ==========")
    print("抽查向量数量:", len(embeddings))

    if len(embeddings) > 0:
        print("向量维度:", len(embeddings[0]))

    # 4. 检查空文本
    empty_count = sum(
        not document or not document.strip()
        for document in documents
    )

    print("\n========== 文本完整性检查 ==========")
    print("有效文本数量:", len(documents) - empty_count)
    print("空文本数量:", empty_count)

    # 5. 查看前两条数据
    print("\n========== 前两条数据 ==========")

    peek_result = collection.peek(limit=2)

    for index, document in enumerate(peek_result["documents"]):
        print(f"\n========== 数据 {index + 1} ==========")
        print("ID:", peek_result["ids"][index])
        print("文本:", document)
        print("Metadata:", peek_result["metadatas"][index])

    # 6. 随机抽查 Chunk
    print("\n========== 随机抽查 Chunk ==========")

    indices = random.sample(
        range(len(ids)),
        min(sample_size, len(ids))
    )

    for index in indices:
        print(f"\n========== Chunk {index + 1} ==========")
        print("ID:", ids[index])
        print("文本:", documents[index])
        print("Metadata:", metadatas[index])


def main():

    # 1. 加载 Markdown
    documents = load_markdown("data/Python 的安装和环境设置.md")

    # 2. 文本切分
    chunks = split_markdown(documents)

    # 3. 文本向量化
    embeddings = embed_chunks(chunks)

    # 4. 向量入库
    saved_count = save_embeddings(chunks, embeddings)

    print(f"本次写入 Chunk 数量：{saved_count}")

    # 5. 获取数据库
    collection = get_collection()

    # 6. 数据库质量检查
    inspect_collection(collection)


if __name__ == "__main__":
    main()