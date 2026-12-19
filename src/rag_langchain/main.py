from src.rag_langchain.ingestion.loader import load_markdown


def main():
    documents = load_markdown("data/docs.md")

    for doc in documents:
        print("文档内容：")
        print(doc.page_content)

        print("\n文档 Metadata：")
        print(doc.metadata)


if __name__ == "__main__":
    main()