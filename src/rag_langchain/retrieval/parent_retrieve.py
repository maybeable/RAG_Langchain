from langchain_core.documents import Document

from rag_langchain.storage.parent_store import (
    get_parent_documents,
)


def retrieve_parent_documents(
    children: list[Document]
) -> list[Document]:

    # 1. 提取父文档 ID
    parent_ids = [
        child.metadata["parent_id"]
        for child in children
    ]

    # 2. 去重，同时保留重排顺序
    parent_ids = list(dict.fromkeys(parent_ids))

    # 3. 批量查询父文档
    parents = get_parent_documents(parent_ids)

    return parents