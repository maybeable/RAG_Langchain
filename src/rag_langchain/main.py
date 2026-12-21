import argparse

from openai import APIError

from rag_langchain.chunks.splitter import split_markdown
from rag_langchain.embedding.save_embedding import save_embeddings
from rag_langchain.generation.answer import build_context, generate_answer
from rag_langchain.loader.loader import load_markdown
from rag_langchain.rerank.reranker import rerank_documents
from rag_langchain.retrieval.retrieve import retrieve_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="检索本地 Markdown，使用 DeepSeek 生成回答")
    parser.add_argument("--query", default="如果我电脑上有多个conda怎么办")
    parser.add_argument("--preview", action="store_true", help="仅查看精排上下文，不调用 DeepSeek")
    args = parser.parse_args()
    query = args.query.strip()
    if not query:
        parser.error("问题不能为空")

    # 加载文档
    documents = load_markdown("data/Python 的安装和环境设置.md")

    # 文本切分
    chunks = split_markdown(documents=documents)
    if not chunks:
        print("文档没有可检索的正文。")
        return

    # 文本向量化和向量化入库
    save_embeddings(chunks=chunks)

    # 召回（粗排）
    retrieval = retrieve_documents(query=query, k=10)

    # 重排
    reranked_docs = rerank_documents(query=query, retrieval=retrieval)

    print(f"问题：{query}", flush=True)
    if args.preview:
        print(build_context(reranked_docs) or "没有检索到资料。")
        return

    # 编号与发送给模型的上下文一致，来源由本地元数据生成。
    try:
        answer = generate_answer(query, reranked_docs)
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        raise SystemExit(f"DeepSeek 请求失败（{type(exc).__name__}，HTTP {status or '无响应'}）") from None
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None

    print(f"\n回答：\n{answer}")
    if reranked_docs:
        print("\n精排资料：")
        for i, doc in enumerate(reranked_docs, 1):
            filename = doc.metadata.get("filename", "未知文档")
            section = doc.metadata.get("section_path", "")
            print(f"[{i}] {filename}  {section}")


if __name__ == "__main__":
    main()
