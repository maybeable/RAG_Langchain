from langchain_core.embeddings import Embeddings
from rag_langchain.embedding.db_confing import get_embedding_model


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
        _embedding_model = get_embedding_model()

    return _embedding_model
