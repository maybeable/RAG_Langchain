import hashlib
import re

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 60

# 匹配 ATX 标题：行首 1-6 个 # 后跟一个空格
HEADER_PATTERN = re.compile(r"^(#{1,6}) (.+)$")


def get_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator="end",  # 将代码块结束标记保留在上一段末尾
    )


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


def create_parent_document(
    document: Document,
    headers: dict,
    body: str,
    section_index: int,
) -> Document:

    #获取标题层级
    titles = [
        headers.get(f"h{i}", "")
        for i in range(1, 7)
    ]

    #构建章节路径
    section_path = " > ".join(
        title for title in titles if title
    )

    #获取原始文档来源
    source = document.metadata["source"]

    #生成父文档唯一 ID
    key = f"{source}\n{section_index}\n{section_path}"

    parent_id = hashlib.sha256(
        key.encode("utf-8")
    ).hexdigest()

    #构建父文档
    parent = Document(
        page_content=body.strip(),
        metadata={
            **document.metadata,
            **headers,
            "section_path": section_path,
            "section_index": section_index,
            "parent_id": parent_id,
        },
    )

    return parent

# 根据父文档创建子文档
def create_child_documents(
    parent: Document,
    recursive_splitter: RecursiveCharacterTextSplitter,
) -> list[Document]:

    # 获取父文档章节路径
    section_path = parent.metadata["section_path"]

    # 对父文档正文进行递归切分
    texts = recursive_splitter.split_text(
        parent.page_content
    )

    # 清理空白切片
    chunks = [
        text.strip()
        for text in texts
        if text.strip()
    ]

    children = []

    # 遍历切片，构建子文档
    for index, chunk in enumerate(chunks):

        # 切分后注入章节前缀
        content = (
            f"所属章节：{section_path}\n\n{chunk}"
            if section_path else chunk
        )

        # 创建子文档，继承父文档 Metadata
        child = Document(
            page_content=content,
            metadata={
                **parent.metadata,
                "chunk_index": index,
                "chunk_count": len(chunks),
            },
        )

        children.append(child)

    return children


def split_markdown(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[dict[str, Document], list[Document]]:
    
    # 创建递归切分器
    splitter = get_splitter(
        chunk_size,
        chunk_overlap,
    )
    # 初始化父子文档
    parents: dict[str, Document] = {}
    children: list[Document] = []

    # 遍历原始文档
    for document in documents:

        # 第一次切分：根据 Markdown 标题划分章节
        sections = split_by_headers(
            clean_markdown(document.page_content)
        )

        section_index = 0
        
        # 遍历每个章节
        for headers, body in sections:

            # 过滤空白章节
            body = body.strip()
            if not body:
                continue

            # 创建父文档
            parent = create_parent_document(
                document=document,
                headers=headers,
                body=body,
                section_index=section_index,
            )

            # 保存父文档
            parent_id = parent.metadata["parent_id"]

            parents[parent_id] = parent

            # 创建子文档
            child_docs = create_child_documents(
                parent=parent,
                recursive_splitter=splitter,
            )

            # 保存子文档
            children.extend(child_docs)

            section_index += 1

    return parents, children
