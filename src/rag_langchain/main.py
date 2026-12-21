from rag_langchain.loader.loader import load_markdown
from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.embedding.save_embedding import save_embeddings
from rag_langchain.retrieval.retrieve import retrieve_documents
from rag_langchain.rerank.reranker import rerank_documents

def main():

    # 加载文档
    documents = load_markdown("data/Python 的安装和环境设置.md")

    # 文本切分
    chunks = split_markdown(documents=documents)

    # 文本向量化和向量化入库
    save_embeddings(chunks=chunks)

    # 召回（粗排）
    query = "如果我电脑上有多个conda怎么办"
    retrieval = retrieve_documents(query=query, k=10)

    # 重排
    reranked_docs = rerank_documents(query=query, retrieval=retrieval)

if __name__ == "__main__":
    main()
