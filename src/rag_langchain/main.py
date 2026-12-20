from rag_langchain.loader.loader import load_markdown
from rag_langchain.chunks.splitter import split_markdown



def main():

    # 1. 加载文档
    documents = load_markdown("data/Python 的安装和环境设置.md")

    # 2. 文本切分
    chunks = split_markdown(documents)

   
    

if __name__ == "__main__":
    main()