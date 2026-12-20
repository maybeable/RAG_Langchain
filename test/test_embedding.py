from rag_langchain.storage.db_config import get_vector_store


def main():
    # 1. 获取向量数据库（Embedding 模型由 storage 自动挂载，无需手动向量化）
    vector_store = get_vector_store()

    # 2. 读取库中实际落盘的向量
    result = vector_store.get(include=["documents", "embeddings"])

    stored_documents = result["documents"] or []

    # embeddings 是 numpy 数组，不能用 `or []`（空数组真值歧义会报错）
    stored_embeddings = result["embeddings"]
    embedding_count = 0 if stored_embeddings is None else len(stored_embeddings)

    print(f"库中文档数量：{len(stored_documents)}")
    print(f"库中向量数量：{embedding_count}")

    if embedding_count == 0:
        print("库中没有向量，请先运行 test_storage.py 入库。")
        return

    print(f"向量维度：{len(stored_embeddings[0])}")
    print(f"第一个向量：{stored_embeddings[0][:10]}")

    # 3. 校验向量与文档数量一致
    assert len(stored_documents) == embedding_count, (
        f"向量数量不匹配！"
        f"文档数量：{len(stored_documents)}，"
        f"向量数量：{embedding_count}"
    )

    print("校验通过：文档与向量数量一致。")


if __name__ == "__main__":
    main()
