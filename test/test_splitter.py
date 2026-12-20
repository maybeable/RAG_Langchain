"""
切分器测试。

重点覆盖历史上出现过的缺陷：
- 代码围栏与 Python 缩进被清洗函数破坏
- 章节前缀只盖住每个章节的第一个 chunk
- 残留 --- 分隔线与极短噪声 chunk
- 四级标题未被纳入切分
"""

from rag_langchain.chunks.splitter import clean_markdown, split_markdown


# ---------------------------------------------------------------------------
# clean_markdown
# ---------------------------------------------------------------------------

def test_clean_markdown_removes_horizontal_rules():
    """独占一行的 --- 分隔线应被删除。"""

    text = "正文一\n\n---\n\n正文二"

    result = clean_markdown(text)

    assert "---" not in result
    assert "正文一" in result and "正文二" in result


def test_clean_markdown_keeps_code_fence_and_bold():
    """反引号与 ** 是代码块和语义的载体，绝不能删。"""

    text = "安装 `requests` **很重要**\n\n```bash\npip install requests\n```"

    result = clean_markdown(text)

    assert "```bash" in result
    assert "`requests`" in result
    assert "**很重要**" in result


def test_clean_markdown_keeps_inline_dashes():
    """正文行内出现的 --- 不应被误删。"""

    text = "用 --- 表示分隔"

    assert clean_markdown(text) == text


# ---------------------------------------------------------------------------
# split_markdown：章节上下文
# ---------------------------------------------------------------------------

def test_every_chunk_has_section_prefix(chunks):
    """每个 chunk 都必须带章节前缀，否则召回后无法判断归属。"""

    missing = [
        i for i, chunk in enumerate(chunks, 1)
        if not chunk.page_content.startswith("所属章节：")
    ]

    assert not missing, f"以下 chunk 丢失章节前缀：{missing}"


def test_section_path_in_metadata(chunks):
    """section_path 应写入 metadata，且与正文前缀一致。"""

    for chunk in chunks:
        section_path = chunk.metadata.get("section_path")
        assert section_path, "metadata 缺少 section_path"
        assert section_path in chunk.page_content


def test_h4_headings_captured(chunks):
    """#### 四级标题应被纳入切分，否则 4.2.1/4.2.2/4.2.3 会挤在一起。"""

    section_paths = [chunk.metadata.get("section_path", "") for chunk in chunks]

    h4_chunks = [path for path in section_paths if "4.2." in path]

    assert len(h4_chunks) >= 3, f"四级标题未被单独切分：{h4_chunks}"


# ---------------------------------------------------------------------------
# split_markdown：代码完整性
# ---------------------------------------------------------------------------

def test_code_fence_preserved(chunks):
    """代码围栏 ``` 应完整保留。"""

    joined = "\n".join(chunk.page_content for chunk in chunks)

    assert "```bash" in joined
    assert "```python" in joined


def test_python_indentation_preserved(chunks):
    """Python 缩进是语法的一部分，不能被削平。"""

    joined = "\n".join(chunk.page_content for chunk in chunks)

    assert 'def make_data():' in joined
    assert '    data = {"message"' in joined, "函数体缩进丢失"


def test_inline_code_preserved(chunks):
    """行内代码标记应保留。"""

    joined = "\n".join(chunk.page_content for chunk in chunks)

    assert "`requests`" in joined
    assert "`.venv`" in joined


# ---------------------------------------------------------------------------
# split_markdown：噪声与尺寸
# ---------------------------------------------------------------------------

def test_no_noise_chunks(chunks):
    """去掉前缀后，有效正文不得过短。"""

    def body_len(chunk) -> int:
        text = chunk.page_content
        if text.startswith("所属章节"):
            return len(text.split("\n\n", 1)[-1].strip())
        return len(text.strip())

    short = [
        (i, body_len(chunk))
        for i, chunk in enumerate(chunks, 1)
        if body_len(chunk) < 30
    ]

    assert not short, f"存在噪声 chunk（序号, 有效正文长度）：{short}"


def test_no_dangling_horizontal_rules(chunks):
    """切分结果不应残留独占一行的 ---。"""

    import re

    dangling = [
        i for i, chunk in enumerate(chunks, 1)
        if re.search(r"^\s*---+\s*$", chunk.page_content, re.M)
    ]

    assert not dangling, f"以下 chunk 残留分隔线：{dangling}"


def test_chunk_size_within_limit(chunks):
    """正文长度不应超过 chunk_size 上限。

    注意：chunk_size 约束的是正文，章节前缀是切分后额外注入的，
    因此实际 page_content 长度可能略超上限。
    """

    def body_len(chunk) -> int:
        text = chunk.page_content
        if text.startswith("所属章节"):
            return len(text.split("\n\n", 1)[-1].strip())
        return len(text.strip())

    oversized = [
        (i, body_len(chunk))
        for i, chunk in enumerate(chunks, 1)
        if body_len(chunk) > 800
    ]

    assert not oversized, f"以下 chunk 正文超过上限：{oversized}"


def test_metadata_contains_source(chunks):
    """源文件信息应保留，便于溯源。"""

    for chunk in chunks:
        assert chunk.metadata.get("filename")
        assert chunk.metadata.get("source")


# ---------------------------------------------------------------------------
# split_markdown：参数与边界
# ---------------------------------------------------------------------------

def test_split_empty_document_list():
    """空输入应返回空列表，不抛异常。"""

    assert split_markdown([]) == []


def test_split_is_deterministic(documents):
    """切分是确定性的，同样输入应得到同样结果。"""

    first = split_markdown(documents)
    second = split_markdown(documents)

    assert [c.page_content for c in first] == [c.page_content for c in second]
