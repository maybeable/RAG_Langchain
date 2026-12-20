from rag_langchain.loader.loader import load_markdown
from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.embedding.save_embedding import save_embeddings
from rag_langchain.retrieval.retrieve import retrieve_documents

def main():

    # 加载文档
    documents = load_markdown("data/Python 的安装和环境设置.md")

    # 文本切分
    chunks = split_markdown(documents)

    # 文本向量化和向量化入库
    save_embeddings(chunks)

    # 召回（粗排）
    query = "怎么安装python？"
    retrieval = retrieve_documents(query)
    print(retrieval)

if __name__ == "__main__":
    main()