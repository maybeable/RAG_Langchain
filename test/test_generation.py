import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag_langchain.generation import answer


def test_generate_answer_preserves_order_and_omits_local_metadata(monkeypatch):
    docs = [
        Document(page_content="conda deactivate", metadata={"file_path": "private/path"}),
        Document(page_content="conda activate"),
    ]

    def reply(prompt):
        system, question = prompt.to_messages()
        assert system.type == "system"
        assert "如何退出？" in question.content
        assert "[1] conda deactivate\n\n[2] conda activate" in question.content
        assert "private/path" not in question.content
        return AIMessage(content="执行 `conda deactivate`。[1]")

    monkeypatch.setattr(answer, "get_llm", lambda: RunnableLambda(reply))
    assert answer.generate_answer("如何退出？", docs) == "执行 `conda deactivate`。[1]"


@pytest.mark.parametrize("docs", [[], [Document(page_content="  ")]])
def test_no_evidence_skips_model(monkeypatch, docs):
    monkeypatch.setattr(answer, "get_llm", lambda: pytest.fail("无资料时不应调用模型"))
    assert "没有检索到" in answer.generate_answer("如何退出？", docs)


def test_empty_model_response(monkeypatch):
    monkeypatch.setattr(answer, "get_llm", lambda: RunnableLambda(lambda _: AIMessage(content="")))
    with pytest.raises(RuntimeError, match="空回答"):
        answer.generate_answer("如何退出？", [Document(page_content="conda deactivate")])
