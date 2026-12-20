import random

from rag_langchain.loader.loader import load_markdown
from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.storage.storage import save_embeddings
from rag_langchain.storage.db_config import get_vector_store


def inspect_collection(
    vector_store,
    sample_size: int = 5,
    query: str = "Python 的安装和环境设置",
):
    """
    使用 LangChain Chroma 公开 API 检查向量数据库。
    """

    # 1. 获取数据库中的文档、Metadata 和 ID
    result = vector_store.get(
        include=["documents", "metadatas"]
    )

    ids = result["ids"]
    documents = result["documents"] or []
    metadatas = result["metadatas"] or []

    total_count = len(ids)

    print("\n========== 数据库基本信息 ==========")
    print("Chunk 总数量:", total_count)

    if total_count == 0:
        print("数据库为空，检查结束。")
        return

    # 2. 检查 Embedding
    embedding_result = vector_store.get(
        limit=5,
        include=["embeddings"],
    )

    embeddings = embedding_result["embeddings"]

    print("\n========== Embedding 检查 ==========")
    print("抽查向量数量:", len(embeddings))

    if len(embeddings) > 0:
        print("向量维度:", len(embeddings[0]))
        print("向量是否为空:", len(embeddings[0]) == 0)

    # 3. 检查文本完整性
    empty_count = sum(
        not document or not document.strip()
        for document in documents
    )

    print("\n========== 文本完整性检查 ==========")
    print("有效文本数量:", len(documents) - empty_count)
    print("空文本数量:", empty_count)

    # 4. 检查 Metadata
    empty_metadata_count = sum(
        not metadata
        for metadata in metadatas
    )

    print("\n========== Metadata 检查 ==========")
    print("Metadata 数量:", len(metadatas))
    print("空 Metadata 数量:", empty_metadata_count)

    # 5. 查看前两条数据
    print("\n========== 前两条数据 ==========")

    for index in range(min(2, total_count)):
        print(f"\n========== 数据 {index + 1} ==========")
        print("ID:", ids[index])
        print("文本:", documents[index])
        print("Metadata:", metadatas[index])

    # 6. 随机抽查 Chunk
    print("\n========== 随机抽查 Chunk ==========")

    indices = random.sample(
        range(total_count),
        min(sample_size, total_count),
    )

    for index in indices:
        print(f"\n========== Chunk {index + 1} ==========")
        print("ID:", ids[index])
        print("文本:", documents[index])
        print("Metadata:", metadatas[index])

    # 7. 测试向量检索
    print("\n========== 向量检索测试 ==========")

    search_results = vector_store.similarity_search_with_score(
        query=query,
        k=min(5, total_count),
    )

    print("查询内容:", query)
    print("召回数量:", len(search_results))

    for index, (document, score) in enumerate(search_results):
        print(f"\n========== 检索结果 {index + 1} ==========")
        print("距离分数:", round(score, 4))
        print("文本:", document.page_content)
        print("Metadata:", document.metadata)


def main():

    # 1. 加载 Markdown
    documents = load_markdown(
        "data/Python 的安装和环境设置.md"
    )

    print("原始文档数量:", len(documents))

    # 2. 文本切分
    chunks = split_markdown(documents)

    print("本次切片数量:", len(chunks))

    # 3. 文本自动向量化并入库
    saved_count = save_embeddings(chunks)

    print("\n本次提交入库 Chunk 数量:", saved_count)

    # 4. 获取向量数据库
    vector_store = get_vector_store()

    # 5. 数据库质量检查
    inspect_collection(
        vector_store,
        sample_size=5,
        query="Python 如何安装和配置运行环境？",
    )


if __name__ == "__main__":
    main()
