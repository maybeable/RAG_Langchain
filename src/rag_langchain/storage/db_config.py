from pathlib import Path
import chromadb


# 向量数据库配置
DB_PATH = Path("chroma_db")
COLLECTION_NAME = "rag_knowledge"


def get_collection():
    """
    获取 ChromaDB Collection。

    如果不存在则自动创建。
    """

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        }
    )

    return collection