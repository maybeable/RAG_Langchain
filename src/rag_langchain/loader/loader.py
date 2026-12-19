from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


def load_markdown(file_path: str | Path) -> list[Document]:
    """
    加载 Markdown 文档。

    Args:
        file_path: Markdown 文件路径。

    Returns:
        list[Document]: LangChain Document 对象列表。
    """

    # 1. 检查文件是否存在
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")


    # 2. 检查文件格式
    if path.suffix.lower() != ".md":
        raise ValueError(f"不支持的文件格式: {path.suffix}")

    # 3. 创建加载器
    loader = TextLoader(
        file_path=str(path),
        encoding="utf-8"
    )

    # 4. 加载文档
    documents = loader.load()

    # 5. 补充 Metadata
    for doc in documents:
        doc.metadata.update({
            "filename": path.name,
            "file_path": str(path.resolve()),
            "file_type": "markdown"
        })

    return documents
