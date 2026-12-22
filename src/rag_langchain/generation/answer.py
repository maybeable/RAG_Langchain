from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from rag_langchain.generation.prompt import ANSWER_PROMPT
from rag_langchain.models.llm import get_llm

# 按精排顺序编号。正文已有章节前缀，无需发送本地路径等元数据
def build_context(documents: list[Document]) -> str:
    text = "\n\n".join(
        f"[{i}] {doc.page_content.strip()}"
        for i, doc in enumerate(documents, 1)
    )
    return text


def generate_answer(query: str, documents: list[Document]) -> str:

    if not any(doc.page_content.strip() for doc in documents):
        return "知识库中没有检索到可用资料。"

    chain = ANSWER_PROMPT | get_llm() | StrOutputParser()
    
    answer = chain.invoke({"query": query, "context": build_context(documents)})

    if not answer.strip():
        raise RuntimeError("生成模型返回了空回答。")
    
    return answer.strip()
