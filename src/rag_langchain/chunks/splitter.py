import re
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

def clean_markdown(text: str) -> str:
    """
    清洗 Markdown 文本，去除加粗和行内代码标记。

    Args:
        text: 原始 Markdown 文本。

    Returns:
        str: 清洗后的文本。
    """

    # 去除加粗标记 **
    text = text.replace("**", "")

    # 去除行内代码标记 `
    text = text.replace("`", "")

    return text


def split_markdown(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    # min_chars: int=120
) -> list[Document]:
    """
    对 Markdown 文档进行结构化切分。

    Args:
        documents: Loader 加载的 Document 列表。
        chunk_size: 每个文本块的最大字符数。
        chunk_overlap: 相邻文本块的重叠字符数。
        min_chunk_size: 最小 Chunk 长度，小于该值时尝试合并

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
        strip_headers=False,
    )
    

    # 3. 创建递归字符切分器
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    all_chunks = []

    # 4. 遍历原始文档
    for document in documents:

        # 预处理：清洗 Markdown 文本
        cleaned_text = clean_markdown(document.page_content)

        # 第一次切分：根据 Markdown 标题划分章节
        sections = markdown_splitter.split_text(
            cleaned_text
        )
        
        # 5. 遍历每个章节
        for section in sections:

            # 过滤没有实际正文的 Section
            if not section.page_content.strip():
                continue
            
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

            # meta = {
            #     **document.metadata,
            #     **section.metadata,
            #     "section_path": section_path,
            # }
            
            # 6. 保存切分结果
            for chunk in chunks:

                # 过滤空 Chunk
                if not chunk.strip():
                    continue

                # 合并过短碎块
                # if (
                #     chunks
                #     and len(p) < min_chars
                #     and chunks[-1].metadata.get("h1") == meta.get("h1")
                #     and chunks[-1].metadata.get("h2") == meta.get("h2")
                # ):
                #     chunks[-1].page_content += "\n\n" + p

                # else:
                #     chunks.append(
                #         Document(
                #             page_content=p,
                #             metadata=meta
                #         )
                # #     )
                # if (
                #     all_chunks
                #     and len(chunk) < min_chars
                #     and all_chunks[-1].metadata.get("h1") == h1
                #     and all_chunks[-1].metadata.get("h2") == h2
                #     and len(all_chunks[-1].page_content) + len(chunk) + 2 <= chunk_size
                # ):
                #     all_chunks[-1].page_content += "\n\n" + chunk

                # else:
                #     all_chunks.append(
                #         Document(
                #             page_content=chunk,
                #             metadata=meta.copy()
                #         )
                #     )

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
