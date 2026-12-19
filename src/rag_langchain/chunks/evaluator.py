from collections import Counter
from langchain_core.documents import Document

def evaluate_chunks(chunks: list[Document]) -> None:
    if not chunks:
        print("没有生成任何 Chunk")
        return

    lengths = [len(chunk.page_content) for chunk in chunks]

    print("\n========== 切分质量报告 ==========")
    print(f"Chunk 总数：{len(chunks)}")
    print(f"平均长度：{sum(lengths) / len(lengths):.2f}")
    print(f"最短长度：{min(lengths)}")
    print(f"最长长度：{max(lengths)}")

    empty_count = sum(
        not chunk.page_content.strip()
        for chunk in chunks
    )

    print(f"空 Chunk 数量：{empty_count}")

    section_counts = Counter(
        chunk.metadata.get("section_path", "未分类")
        for chunk in chunks
    )

    print("\n========== 章节分布 ==========")

    for section, count in section_counts.items():
        print(f"{section}: {count} 个")