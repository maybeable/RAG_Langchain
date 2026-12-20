from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings



# Embedding 模型配置

MODEL_NAME = "BAAI/bge-small-zh-v1.5"

MODEL_KWARGS = {
    "device": "cpu",
}

ENCODE_KWARGS = {
    "batch_size": 32,
    "normalize_embeddings": True,
}

# 向量数据库配置
DB_PATH = Path("chroma_db")
COLLECTION_NAME = "rag_knowledge"


# 懒加载：模型在首次调用时才初始化，避免 import 阶段就加载权重
_embedding_model: Embeddings | None = None


def get_embeddings() -> Embeddings:
    """
    获取全局 Embedding 模型（懒加载）。

    首次调用时才加载模型权重，之后复用同一实例。

    Returns:
        Embeddings: Embedding 模型对象。
    """

    global _embedding_model

    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            model_kwargs=MODEL_KWARGS,
            encode_kwargs=ENCODE_KWARGS,
        )

    return _embedding_model


def get_vector_store() -> Chroma:
    """
    获取 LangChain Chroma 向量数据库。

    Embedding 模型已挂载到向量库上，写入与检索时的向量化
    均由 Chroma 自动完成，无需手动调用 embedding。

    Returns:
        Chroma: 向量数据库对象。
    """

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(DB_PATH),
        collection_metadata={
            "hnsw:space": "cosine"
        },
    )
