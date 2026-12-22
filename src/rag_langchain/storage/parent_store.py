from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore


# 初始化父文档存储
parent_store = InMemoryStore()


# 保存父文档
def save_parent_documents(
    parents: dict[str, Document]
) -> None:

    parent_store.mset(list(parents.items()))


# 根据 ID 批量查询父文档
def get_parent_documents(
    parent_ids: list[str]
) -> list[Document]:

    documents = parent_store.mget(parent_ids)

    return [
        doc for doc in documents
        if doc is not None
    ]