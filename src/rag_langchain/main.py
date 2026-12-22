import asyncio

from rag_langchain.generation.answer import generate_answer
from rag_langchain.loader.loader import load_markdown
from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.storage.parent_store import save_parent_documents
from rag_langchain.storage.child_store import save_child_documents
from rag_langchain.rerank.reranker import rerank_documents
from rag_langchain.retrieval.retrieve import retrieve_documents
from rag_langchain.retrieval.parent_retrieve import (
    retrieve_parent_documents,
)


async def run() -> None:

    # 1. 加载文档
    documents = load_markdown(
        "data/Python 的安装和环境设置.md"
    )

    # 2. 父子文档切分
    parents, children = split_markdown(documents)

    print(f"父文档数量：{len(parents)}")
    print(f"子文档数量：{len(children)}")
    if not children:
        return

    # 3. 保存父文档
    save_parent_documents(parents)

    # 4. 子文档向量化入库
    vector_store = await asyncio.to_thread(
        save_child_documents,
        children,
    )

    query = "如果我电脑上有多个conda怎么办"

    # 5. 召回
    retrieval = await retrieve_documents(vector_store, query, k=10)

    # 6. 重排
    reranked_docs = await asyncio.to_thread(
        rerank_documents,
        query,
        retrieval,
    )

    # 7. 父文档回查
    parent_docs = retrieve_parent_documents(reranked_docs)

    # 8. 打印结果
    print(f"召回数量：{len(retrieval)}")
    print(f"重排数量：{len(reranked_docs)}")
    print(f"父文档数量：{len(parent_docs)}")

    for i, doc in enumerate(parent_docs, start=1):

        print("\n" + "=" * 60)
        print(f"【父文档 {i}】")
        print(f"章节：{doc.metadata['section_path']}")
        print(f"正文长度：{len(doc.page_content)}")

        print(doc.page_content)

    answer = await asyncio.to_thread(generate_answer, query, parent_docs)
    print(answer)


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
