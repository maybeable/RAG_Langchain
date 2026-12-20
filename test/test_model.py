"""
Embedding 模型工厂测试。

只验证 model.py 中与模型本身相关的行为：
懒加载、单例、向量维度、归一化。

向量落盘后的完整性校验见 test_save_embedding.py。
"""

import numpy as np

from rag_langchain.embedding import model as embedding_model
from rag_langchain.embedding.model import get_embeddings


def test_model_is_lazy_loaded():
    """模型在首次调用前不应被实例化（避免 import 阶段加载权重）。"""

    embedding_model._embedding_model = None

    assert embedding_model._embedding_model is None

    get_embeddings()

    assert embedding_model._embedding_model is not None


def test_model_is_singleton():
    """重复调用应复用同一实例，避免重复加载权重。"""

    assert get_embeddings() is get_embeddings()


def test_embedding_dimension():
    """bge-small-zh-v1.5 应输出 512 维向量。"""

    vector = get_embeddings().embed_query("怎么安装 Python？")

    assert len(vector) == 512


def test_query_embedding_is_normalized():
    """配置了 normalize_embeddings，向量模长应为 1。"""

    vector = get_embeddings().embed_query("怎么安装 Python？")

    assert abs(np.linalg.norm(vector) - 1.0) < 1e-5


def test_document_embedding_shape():
    """批量向量化应与输入文本一一对应。"""

    texts = ["安装 Python", "创建虚拟环境", "退出 conda"]

    vectors = get_embeddings().embed_documents(texts)

    assert len(vectors) == len(texts)
    assert all(len(v) == 512 for v in vectors)


def test_similar_texts_closer_than_unrelated():
    """语义相近的文本，其向量距离应小于无关文本。"""

    model = get_embeddings()

    query = "怎么安装 Python？"
    related = "Python 的安装步骤"
    unrelated = "今天天气不错"

    q, r, u = (
        np.array(model.embed_query(query)),
        np.array(model.embed_query(related)),
        np.array(model.embed_query(unrelated)),
    )

    related_dist = 1 - float(q @ r)
    unrelated_dist = 1 - float(q @ u)

    assert related_dist < unrelated_dist, (
        f"语义相近的距离({related_dist:.4f})应小于无关文本({unrelated_dist:.4f})"
    )


def test_vector_store_uses_model(isolated_store):
    """向量库应挂载同一个 Embedding 模型。"""

    assert isolated_store._embedding_function is get_embeddings()
