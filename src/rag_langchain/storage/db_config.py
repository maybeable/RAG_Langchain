from pathlib import Path
from langchain_chroma import Chroma

from rag_langchain.embedding.embedding import get_embeddings


# 向量数据库配置
DB_PATH = Path("chroma_db")
COLLECTION_NAME = "rag_knowledge"


def get_vector_store() -> Chroma:
    """
    获取 LangChain Chroma 向量数据库。
    """

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(DB_PATH),
        collection_metadata={
            "hnsw:space": "cosine"
        },
    )