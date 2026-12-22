
from functools import cache

from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

MODEL_KWARGS = {
    "device": "cpu",
}

TOP_N = 3


@cache
def get_reranker() -> CrossEncoderReranker:
    """首次调用时加载重排模型。"""
    model = HuggingFaceCrossEncoder(
        model_name=MODEL_NAME,
        model_kwargs=MODEL_KWARGS,
    )
    return CrossEncoderReranker(model=model, top_n=TOP_N)
