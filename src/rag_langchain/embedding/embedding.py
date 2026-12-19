from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


# Embedding 模型配置
MODEL_NAME = "BAAI/bge-small-zh-v1.5"


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    初始化 Embedding 模型。
    """

    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "batch_size": 32,
            "normalize_embeddings": True,
        },
    )


# 全局初始化，避免每次调用都重新加载模型
embedding_model = get_embedding_model()


def embed_chunks(
    chunks: list[Document],
) -> list[list[float]]:
    """
    将文本 Chunk 转换为向量。

    Args:
        chunks: 切分后的 LangChain Document 列表。

    Returns:
        list[list[float]]: 每个 Chunk 对应一个向量。
    """

    if not chunks:
        return []

    # 提取文本内容
    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    # 批量向量化
    embeddings = embedding_model.embed_documents(texts)

    return embeddings


def embed_query(query: str) -> list[float]:
    """
    将用户查询转换为向量。
    """

    return embedding_model.embed_query(query)
