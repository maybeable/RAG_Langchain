from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag_langchain.models.embedding import get_embeddings


def save_child_documents(
    children: list[Document]
) -> Chroma:

    vector_store = Chroma.from_documents(
        documents=children,
        embedding=get_embeddings(),
        collection_name="rag_parent_child_demo",
        collection_metadata={
            "hnsw:space": "cosine"
        },
    )

    return vector_store