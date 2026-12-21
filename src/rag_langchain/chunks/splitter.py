import re

from langchain_core.documents import Document

from rag_langchain.model.splitter import CHUNK_OVERLAP, CHUNK_SIZE, get_splitter


# 匹配 ATX 标题：行首 1-6 个 # 后跟一个空格
HEADER_PATTERN = re.compile(r"^(#{1,6}) (.+)$")

# 清洗 Markdown 文本，仅移除水平分隔线
def clean_markdown(text: str) -> str:

    # 只删除独占一行的 --- 水平分隔线，保留正文中出现的 ---
    return re.sub(r"^[ \t]*-{3,}[ \t]*$", "", text, flags=re.MULTILINE,)


def split_by_headers(text: str) -> list[tuple[dict, str]]:

    #按 Markdown 标题切分章节，保留行首空白。

    sections: list[tuple[dict, str]] = []

    headers: dict[str, str] = {}
    buffer: list[str] = []
    in_code_block = False

    for line in text.split("\n"):

        # 代码围栏：切换状态，围栏行本身原样保留
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            buffer.append(line)
            continue

        # 代码块内的 # 不是标题
        match = None if in_code_block else HEADER_PATTERN.match(line)

        if match:

            # 收尾上一个章节
            if buffer:
                sections.append((dict(headers), "\n".join(buffer)))
                buffer = []

            level = len(match.group(1))

            # 进入更浅层级时，清掉同级及更深标题
            for key in list(headers):
                if int(key[1]) >= level:
                    del headers[key]

            headers[f"h{level}"] = match.group(2).strip()
            continue

        buffer.append(line)

    if buffer:
        sections.append((dict(headers), "\n".join(buffer)))

    return sections


def split_markdown(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    
    # 1. 创建 Markdown 切分器
    recursive_splitter = get_splitter(chunk_size, chunk_overlap)

    all_chunks = []

    # 2. 遍历原始文档
    for document in documents:

        # 第一次切分：根据 Markdown 标题划分章节
        sections = split_by_headers(
            clean_markdown(document.page_content)
        )
        
        # 3. 遍历每个章节
        for headers, body in sections:

            # 过滤没有实际正文的 Section
            body = body.strip()
            if not body:
                continue

            # 获取标题层级
            h1 = headers.get("h1", "")
            h2 = headers.get("h2", "")
            h3 = headers.get("h3", "")
            h4 = headers.get("h4", "")

            # 构建章节路径
            section_path = " > ".join(title for title in [h1, h2, h3, h4] if title)

            # 先切正文（不带前缀，避免前缀吃掉 chunk 额度）
            for chunk in recursive_splitter.split_text(body):

                chunk = chunk.strip()
                # 仅过滤空白 chunk，保留有意义的短文本
                if not chunk:
                    continue

                # 切分【之后】逐 chunk 注入前缀 —— 每个 chunk 都有上下文
                content = f"所属章节：{section_path}\n\n{chunk}" if section_path else chunk
                all_chunks.append(
                    Document(
                        page_content=content,
                        metadata={
                            **document.metadata,
                            **headers,
                            "section_path": section_path,
                        },
                    )
                )

    return all_chunks
