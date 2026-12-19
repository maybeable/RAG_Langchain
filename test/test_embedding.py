from rag_langchain.loader.loader import load_markdown
from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.embedding.embedding import embed_chunks


def main():
    # 1. 加载文档
    documents = load_markdown("data/Python 的安装和环境设置.md")

    # 2. 文本切分
    chunks = split_markdown(documents)

    # 3. 文本向量化
    embeddings = embed_chunks(chunks)
    
    # 4. 检查 Chunk 和向量数量是否一致
    assert len(chunks) == len(embeddings), (
        f"向量数量不匹配！"
        f"Chunk 数量：{len(chunks)}，"
        f"Embedding 数量：{len(embeddings)}"
    )

    # 5. 检查结果
    print(f"Chunk 数量：{len(chunks)}")
    print(f"Embedding 数量：{len(embeddings)}")

    if embeddings:
        print(f"向量维度：{len(embeddings[0])}")
        print(f"第一个向量：{embeddings[0][:10]}")


if __name__ == "__main__":
    main()