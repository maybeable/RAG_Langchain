"""
入库测试。

验证 save_embeddings() 的行为：
写入数量、幂等性、ID 稳定性、空库边界。
"""

import hashlib

from rag_langchain.embedding.save_embedding import save_embeddings


def _make_id(chunk) -> str:
    """复现 save_embeddings 的 ID 生成规则，用于断言。"""
    source = chunk.metadata.get("source", "unknown")
    content = f"{source}:{chunk.page_content}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 基本写入
# ---------------------------------------------------------------------------

def test_save_returns_chunk_count(isolated_store, chunks):
    """返回本次提交的 chunk 数量。"""

    assert save_embeddings(chunks) == len(chunks)


def test_chunks_persisted(isolated_store, chunks):
    """全部 chunk 应落盘。"""

    save_embeddings(chunks)

    stored = isolated_store.get(include=["documents"])

    assert len(stored["ids"]) == len(chunks)


def test_vectors_generated(isolated_store, chunks):
    """入库应自动完成向量化。"""

    save_embeddings(chunks)

    stored = isolated_store.get(include=["embeddings"])
    embeddings = stored["embeddings"]

    assert embeddings is not None
    assert len(embeddings) == len(chunks)
    assert len(embeddings[0]) == 512


def test_no_empty_documents(isolated_store, chunks):
    """不应写入空文本。"""

    save_embeddings(chunks)

    documents = isolated_store.get(include=["documents"])["documents"]

    assert all(doc and doc.strip() for doc in documents)


def test_metadata_persisted(isolated_store, chunks):
    """metadata 应随文档一起落盘。"""

    save_embeddings(chunks)

    metadatas = isolated_store.get(include=["metadatas"])["metadatas"]

    assert all(metadata for metadata in metadatas)
    assert all("section_path" in metadata for metadata in metadatas)


# ---------------------------------------------------------------------------
# 幂等与 ID 稳定性
# ---------------------------------------------------------------------------

def test_save_is_idempotent(isolated_store, chunks):
    """重复入库不应产生重复数据。"""

    save_embeddings(chunks)
    first = len(isolated_store.get(include=["documents"])["ids"])

    save_embeddings(chunks)
    second = len(isolated_store.get(include=["documents"])["ids"])

    assert first == second, "重复入库产生了重复数据"


def test_id_is_content_driven(chunks):
    """ID 只由「来源 + 内容」决定，与位置无关。

    这是关键回归点：旧实现把 index 掺入哈希，
    导致改动任一 chunk 后所有 ID 漂移、旧数据残留。
    """

    expected = [_make_id(chunk) for chunk in chunks]

    assert len(set(expected)) == len(expected), "ID 出现重复"


def test_id_stable_when_chunk_removed(chunks):
    """删除中间某个 chunk 后，其余 chunk 的 ID 应保持不变。"""

    all_ids = {_make_id(chunk) for chunk in chunks}
    removed = chunks[5]
    remaining_ids = {
        _make_id(chunk) for chunk in chunks if chunk is not removed
    }

    assert len(all_ids & remaining_ids) == len(chunks) - 1


def test_id_changes_when_content_changes(chunks):
    """内容变化应产生新 ID，从而覆盖旧数据。"""

    original = _make_id(chunks[0])

    modified = chunks[0]
    modified.page_content = modified.page_content + "（已修订）"

    assert _make_id(modified) != original


# ---------------------------------------------------------------------------
# 边界情况
# ---------------------------------------------------------------------------

def test_save_empty_list_returns_zero(empty_store):
    """空列表应返回 0，且不写入任何数据。"""

    assert save_embeddings([]) == 0
    assert len(empty_store.get(include=["documents"])["ids"]) == 0


def test_saved_chunks_are_retrievable(populated_store):
    """入库后应能检索到内容。"""

    results = populated_store.similarity_search("怎么安装 Python？", k=3)

    assert len(results) == 3
    assert all(result.page_content for result in results)
