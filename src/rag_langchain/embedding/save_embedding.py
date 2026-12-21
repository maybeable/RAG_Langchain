import hashlib

from langchain_core.documents import Document

from rag_langchain.crud import chroma


def generate_chunk_id(chunk: Document) -> str:
    content = f"{chunk.metadata['source']}:{chunk.page_content}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


# 同步单个文件的全部 Chunk，返回新增数量。空列表不触发删除。
def save_embeddings(chunks: list[Document]) -> int:
    
    if not chunks:
        return 0

    source = chunks[0].metadata["source"]
    if any(chunk.metadata["source"] != source for chunk in chunks):
        raise ValueError("一次只能同步一个来源的文档")

    store = chroma.get_vector_store()
    old_ids = chroma.get_document_ids(store, source)
    current = {generate_chunk_id(chunk): chunk for chunk in chunks}
    added = {key: doc for key, doc in current.items() if key not in old_ids}

    # 先写入新增内容，写入失败时保留旧数据。
    chroma.upsert_documents(store, added)
    chroma.delete_documents(store, old_ids - current.keys())
    return len(added)
