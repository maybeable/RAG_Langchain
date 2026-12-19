from pathlib import Path
from langchain_core.documents import Document


def export_chunks(
    chunks: list[Document],
    output_path: str = "chunks_preview.md",
) -> None:

    output = []

    for index, chunk in enumerate(chunks, start=1):
        output.append(
            f"# Chunk {index}\n\n"
            f"**Metadata:** `{chunk.metadata}`\n\n"
            f"**长度:** {len(chunk.page_content)} 字符\n\n"
            f"{chunk.page_content}\n\n"
            "---\n"
        )

    Path(output_path).write_text(
        "\n".join(output),
        encoding="utf-8",
    )