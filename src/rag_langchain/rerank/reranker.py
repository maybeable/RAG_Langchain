from langchain_core.documents import Document

from rag_langchain.models.rerank import get_reranker


def rerank_with_scores(
    query: str, retrieval: list[tuple[Document, float]]
) -> list[tuple[Document, float]]:
    """保留精排分数，方便对照召回排名。"""
    if not retrieval:
        return []

    reranker = get_reranker()
    documents = [doc for doc, _ in retrieval]
    scores = reranker.model.score([(query, doc.page_content) for doc in documents])
    ranked = [(doc, float(score)) for doc, score in zip(documents, scores, strict=True)]
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked[:reranker.top_n]


def rerank_documents(
    query: str, retrieval: list[tuple[Document, float]]
) -> list[Document]:
    
    return [doc for doc, _ in rerank_with_scores(query, retrieval)]
