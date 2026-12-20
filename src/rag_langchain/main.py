from rag_langchain.loader.loader import load_markdown
from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.embedding.embedding import embed_chunks


def main():

    # 1. 加载文档
    documents = load_markdown("data/Python 的安装和环境设置.md")

    # 2. 文本切分
    chunks = split_markdown(documents)

    # 3. 文本向量化
    embeddings = embed_chunks(chunks)

    # 4. 保存向量
   
    

if __name__ == "__main__":
    main()