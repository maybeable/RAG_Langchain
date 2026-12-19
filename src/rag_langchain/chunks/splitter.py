from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


def split_markdown(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Document]:
    """
    对 Markdown 文档进行结构化切分。

    Args:
        documents: Loader 加载的 Document 列表。
        chunk_size: 每个文本块的最大字符数。
        chunk_overlap: 相邻文本块的重叠字符数。

    Returns:
        list[Document]: 切分后的文本块。
    """

    # 1. 定义 Markdown 标题层级
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]

    # 2. 创建 Markdown 结构切分器
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=True,
    )

    # 3. 创建递归字符切分器
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    all_chunks = []

    # 4. 遍历原始文档
    for document in documents:

        # 第一次切分：根据 Markdown 标题划分章节
        sections = markdown_splitter.split_text(
            document.page_content
        )

        # 5. 遍历每个章节
        for section in sections:

            # 获取标题层级
            h1 = section.metadata.get("h1", "")
            h2 = section.metadata.get("h2", "")
            h3 = section.metadata.get("h3", "")

            # 构建章节路径
            section_path = " > ".join(
                title for title in [h1, h2, h3] if title
            )

            # 将标题上下文添加到正文
            section_content = (
                f"所属章节：{section_path}\n\n"
                f"{section.page_content}"
                if section_path
                else section.page_content
            )

            # 第二次切分：对过长章节进行递归切分
            chunks = recursive_splitter.split_text(
                section_content
            )

            # 6. 保存切分结果
            for chunk in chunks:

                all_chunks.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            **document.metadata,
                            **section.metadata,
                            "section_path": section_path,
                        },
                    )
                )

    return all_chunks
