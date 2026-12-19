from rag_langchain.loader.loader import load_markdown
from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.chunks.evaluator import evaluate_chunks
from rag_langchain.chunks.exporter import export_chunks


def main():

    documents = load_markdown("data/Python 的安装和环境设置.md")

    chunks = split_markdown(documents)

    evaluate_chunks(chunks)

    export_chunks(chunks)


if __name__ == "__main__":
    main()
