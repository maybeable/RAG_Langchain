from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag_langchain.model.embedding import get_embeddings

DB_PATH = Path("chroma_db")
COLLECTION_NAME = "rag_knowledge_bge_m3"


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(DB_PATH),
        collection_metadata={"hnsw:space": "cosine"},
    )


def get_document_ids(store: Chroma, source: str) -> set[str]:
    """只读取指定来源的 ID，避免同步时误删其他文件。"""
    result = store.get(where={"source": source}, include=[])
    return set(result["ids"])


def upsert_documents(store: Chroma, documents: dict[str, Document]) -> None:
    """按 ID 新增或覆盖文档。"""
    if documents:
        store.add_documents(documents=list(documents.values()), ids=list(documents))


def delete_documents(store: Chroma, ids: set[str]) -> None:
    if ids:
        store.delete(ids=list(ids))


def similarity_search(
    store: Chroma, query: str, k: int
) -> list[tuple[Document, float]]:
    """返回文档和余弦距离，距离越小越相关。"""
    return store.similarity_search_with_score(query=query, k=k)
