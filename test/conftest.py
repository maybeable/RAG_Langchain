"""
pytest 公共 fixture。

设计原则：
1. 真实数据源（data/ 下的 Markdown）只读，不修改。
2. 向量库一律落在 tmp_path 临时目录，绝不触碰项目的 chroma_db。
3. 昂贵的产物（文档加载、切分）用 session 作用域复用。
"""

from pathlib import Path

import pytest
from langchain_chroma import Chroma

from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.embedding import model as embedding_model
from rag_langchain.embedding.save_embedding import save_embeddings
from rag_langchain.loader.loader import load_markdown


# 项目根目录（test/ 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "data" / "Python 的安装和环境设置.md"


@pytest.fixture(scope="session")
def data_file() -> Path:
    """测试用 Markdown 源文件路径。"""
    return DATA_FILE


@pytest.fixture(scope="session")
def documents(data_file):
    """加载后的原始文档（session 级，只读）。"""
    return load_markdown(data_file)


@pytest.fixture(scope="session")
def chunks(documents):
    """切分后的 Chunk 列表（session 级，切分是确定性的）。"""
    return split_markdown(documents)


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    """
    指向临时目录的向量库。

    通过 monkeypatch 改写 model 模块的 DB_PATH 与 COLLECTION_NAME，
    使 get_vector_store()（以及依赖它的 retrieve_documents）落在 tmp_path，
    既保证用例隔离，也不污染项目里的 chroma_db。
    """

    monkeypatch.setattr(embedding_model, "DB_PATH", tmp_path / "chroma_test")
    monkeypatch.setattr(
        embedding_model, "COLLECTION_NAME", "test_collection"
    )

    return embedding_model.get_vector_store()


@pytest.fixture
def populated_store(isolated_store, chunks):
    """已写入全部 chunk 的临时向量库。"""
    save_embeddings(chunks)
    return isolated_store


@pytest.fixture
def empty_store(tmp_path, monkeypatch) -> Chroma:
    """完全空白的临时向量库，用于验证空库行为。"""

    monkeypatch.setattr(embedding_model, "DB_PATH", tmp_path / "chroma_empty")
    monkeypatch.setattr(embedding_model, "COLLECTION_NAME", "empty_collection")

    return embedding_model.get_vector_store()
