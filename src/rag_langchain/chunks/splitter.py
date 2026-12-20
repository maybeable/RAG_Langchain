import re
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_text_splitters import Language


def clean_markdown(text: str) -> str:
    """
    清洗 Markdown 文本，仅移除水平分隔线
    """

    # 只删除独占一行的 --- 水平分隔线，保留正文中出现的 ---
    return re.sub(r"^\s*---+\s*$", "", text, flags=re.M)


def split_markdown(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 60,
    # min_chars: int=120
) -> list[Document]:

    # 1. 定义 Markdown 标题层级
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
        ("####", "h4"),
    ]

    # 2. 创建 Markdown 结构切分器
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=True,
    )
    

    # 3. 创建递归字符切分器
    recursive_splitter = RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    all_chunks = []

    # 4. 遍历原始文档
    for document in documents:

        # 第一次切分：根据 Markdown 标题划分章节
        sections = markdown_splitter.split_text(
            clean_markdown(document.page_content)
        )
        
        # 5. 遍历每个章节
        for section in sections:
            
            # 过滤没有实际正文的 Section
            body = section.page_content.strip()
            if not body:
                continue
            
            # 获取标题层级
            h1 = section.metadata.get("h1", "")
            h2 = section.metadata.get("h2", "")
            h3 = section.metadata.get("h3", "")
            h4 = section.metadata.get("h4", "")

            # 构建章节路径
            section_path = " > ".join(title for title in [h1, h2, h3, h4] if title)

            # 先切正文（不带前缀，避免前缀吃掉 chunk 额度）
            for chunk in recursive_splitter.split_text(body):

                chunk = chunk.strip()
                if len(chunk) < 30:          # 丢弃噪声 chunk
                    continue

                # 切分【之后】逐 chunk 注入前缀 —— 每个 chunk 都有上下文
                content = f"所属章节：{section_path}\n\n{chunk}" if section_path else chunk

                all_chunks.append(
                    Document(
                        page_content=content,
                        metadata={
                            **document.metadata,
                            **section.metadata,
                            "section_path": section_path,
                        },
                    )
                )

    return all_chunks
