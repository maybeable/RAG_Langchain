import argparse
import asyncio
from pathlib import Path

from langchain_core.documents import Document

from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.storage.child_store import save_child_documents
from rag_langchain.loader.loader import load_markdown
from rag_langchain.rerank.reranker import rerank_with_scores
from rag_langchain.retrieval.retrieve import retrieve_documents

SOURCE = Path("data/Python 的安装和环境设置.md")
PREVIEW = Path(__file__).with_name("chunks_preview.md")
DEFAULT_QUERY = "如果我电脑上有多个conda怎么办"


def generate_chunk_id(doc: Document) -> str:
    """同一章节内以切片位置区分重复正文，供预览和排名对照使用。"""
    return f"{doc.metadata['parent_id']}:{doc.metadata['chunk_index']}"


def export_chunks(chunks: list[Document], path: Path) -> None:
    """每次重新生成切片预览，保留原有 Markdown 格式。"""
    with path.open("w", encoding="utf-8") as output:
        output.write(f"# 切片预览（共 {len(chunks)} 块）\n")
        for number, doc in enumerate(chunks, 1):
            output.write(f"\n## Chunk {number}\n\n")
            output.write(f"- 来源：{doc.metadata['source']}\n")
            output.write(f"- 长度：{len(doc.page_content)} 字符（含章节前缀）\n")
            output.write(f"- ID：`{generate_chunk_id(doc)}`\n\n")
            output.write(f"{doc.page_content}\n\n---\n")


def print_results(
    title: str,
    results: list[tuple[Document, float]],
    numbers: dict[str, int],
    recall_ranks: dict[str, int] | None = None,
) -> None:
    print(f"\n{'=' * 64}\n{title}（共 {len(results)} 条）")
    for rank, (doc, score) in enumerate(results, 1):
        chunk_id = generate_chunk_id(doc)
        number = numbers.get(chunk_id)
        label = f"Chunk {number}" if number else "其他来源"
        if recall_ranks is not None:
            label += f" | 原召回第 {recall_ranks[chunk_id]} 名"
        print(f"\n{'-' * 64}\n第 {rank} 名 | {label} | {score:.6f}")
        print(f"来源：{doc.metadata['source']}")
        print(doc.page_content, flush=True)


async def run() -> None:
    parser = argparse.ArgumentParser(description="预览 Markdown 切片并对照召回和精排结果")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="检索问题")
    parser.add_argument("--split-only", action="store_true", help="只导出切片，不入库或检索")
    args = parser.parse_args()

    documents = await asyncio.to_thread(load_markdown, SOURCE)
    _, chunks = await asyncio.to_thread(split_markdown, documents)

    await asyncio.to_thread(export_chunks, chunks, PREVIEW)
    print(f"已导出 {len(chunks)} 个切片到 {PREVIEW}", flush=True)
    if args.split_only or not chunks:
        return

    numbers = {generate_chunk_id(doc): i for i, doc in enumerate(chunks, 1)}
    print(f"查询：{args.query}", flush=True)
    vector_store = await asyncio.to_thread(save_child_documents, chunks)
    retrieval = await retrieve_documents(vector_store, args.query, k=10)
    print_results("召回结果 · 余弦距离越小越相关", retrieval, numbers)

    recall_ranks = {
        generate_chunk_id(doc): i for i, (doc, _) in enumerate(retrieval, 1)
    }
    reranked = await asyncio.to_thread(rerank_with_scores, args.query, retrieval)
    print_results("精排结果 · 分数越大越相关", reranked, numbers, recall_ranks)


if __name__ == "__main__":
    asyncio.run(run())
