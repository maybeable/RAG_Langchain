"""
检索测试。

验证 retrieve_documents() 的行为：
召回数量、排序语义、关键问题的召回准确度。

注意：similarity_search_with_score 返回的是余弦距离，
0 表示完全相同，越大越不相关。
"""

import pytest

from rag_langchain.retrieval.retrieve import retrieve_documents


# ---------------------------------------------------------------------------
# 基本行为
# ---------------------------------------------------------------------------

def test_returns_requested_count(populated_store):
    """应返回 k 条结果。"""

    results = retrieve_documents("怎么安装 Python？", k=5)

    assert len(results) == 5


def test_returns_document_and_score(populated_store):
    """返回值应为 (Document, float) 元组。"""

    results = retrieve_documents("怎么安装 Python？", k=1)

    document, score = results[0]

    assert document.page_content
    assert isinstance(score, float)


def test_scores_sorted_ascending(populated_store):
    """距离分数应升序排列（越小越相关）。"""

    results = retrieve_documents("怎么安装 Python？", k=5)

    scores = [score for _, score in results]

    assert scores == sorted(scores), f"分数未升序：{scores}"


def test_k_larger_than_corpus(populated_store, chunks):
    """k 超过库中总数时，应返回全部而非报错。"""

    results = retrieve_documents("Python", k=len(chunks) + 50)

    assert len(results) == len(chunks)


# ---------------------------------------------------------------------------
# 召回质量
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "query, expected_keyword",
    [
        ("怎么安装 Python？", "装 Python"),
        ("怎么退出 conda？", "conda"),
        ("虚拟环境怎么创建？", "venv"),
        ("requirements.txt 是干什么的？", "requirements.txt"),
    ],
)
def test_query_hits_relevant_section(populated_store, query, expected_keyword):
    """关键问题应召回包含对应关键词的 chunk。"""

    results = retrieve_documents(query, k=5)

    top_contents = "\n".join(doc.page_content for doc, _ in results)

    assert expected_keyword in top_contents, (
        f"查询「{query}」前 5 条结果未命中「{expected_keyword}」"
    )


def test_conda_query_ranks_first(populated_store):
    """「怎么退出 conda」的 top1 应落在 conda 相关章节。

    这是切分修复后的核心回归点：
    修复前 chunk 丢失章节前缀，该问题召回不准。
    """

    results = retrieve_documents("怎么退出 conda？", k=1)

    document, _ = results[0]

    assert "conda" in document.page_content


def test_retrieved_chunks_keep_section_context(populated_store):
    """召回的 chunk 应带章节前缀，模型才能判断归属。"""

    results = retrieve_documents("怎么安装 Python？", k=5)

    for document, _ in results:
        assert document.page_content.startswith("所属章节："), (
            "召回的 chunk 丢失章节上下文"
        )


def test_section_path_available_for_citation(populated_store):
    """召回结果应带 section_path，便于溯源引用。"""

    results = retrieve_documents("怎么安装 Python？", k=3)

    for document, _ in results:
        assert document.metadata.get("section_path")


def test_retrieved_chunks_have_source(populated_store):
    """召回结果应保留源文件信息。"""

    results = retrieve_documents("怎么安装 Python？", k=3)

    for document, _ in results:
        assert document.metadata.get("filename")


# ---------------------------------------------------------------------------
# 边界情况
# ---------------------------------------------------------------------------

def test_empty_store_returns_nothing(empty_store):
    """空库检索应返回空列表，不抛异常。"""

    assert retrieve_documents("怎么安装 Python？", k=5) == []


def test_unrelated_query_still_returns_results(populated_store):
    """无关问题也应返回结果，只是距离较大。"""

    results = retrieve_documents("今天天气怎么样？", k=3)

    assert len(results) == 3
    assert all(score > 0 for _, score in results)
