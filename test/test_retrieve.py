
from rag_langchain.retrieval.retrieve import retrieve_documents


def main():

    query = "怎么安装python？"

    results = retrieve_documents(
        query=query,
        k=5,
    )

    for i, (doc, score) in enumerate(results, 1):

        print(f"\n{'=' * 60}")
        print(f"召回结果：{i}")
        print(f"距离分数：{score}")
        print(f"Metadata：{doc.metadata}")
        print(f"内容：\n{doc.page_content}")


if __name__ == "__main__":
    main()
