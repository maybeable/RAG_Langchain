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

    def body_len(chunk: Document) -> int:
        """
        计算去掉"所属章节：..."前缀后的有效正文长度。

        每个 chunk 都带有章节前缀，直接 strip() 永远非空，
        会导致原有的"空 Chunk"指标恒为 0，无法发现真实噪声。
        """
        text = chunk.page_content

        if text.startswith("所属章节"):
            # 前缀与正文之间以空行分隔，取最后一个分段
            return len(text.split("\n\n", 1)[-1].strip())

        return len(text.strip())

    short_count = sum(body_len(chunk) < 30 for chunk in chunks)

    print(f"有效正文过短（<30）的 Chunk 数量：{short_count}")

    section_counts = Counter(
        chunk.metadata.get("section_path", "未分类")
        for chunk in chunks
    )

    print("\n========== 章节分布 ==========")

    for section, count in section_counts.items():
        print(f"{section}: {count} 个")