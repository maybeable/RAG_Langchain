from functools import cache

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

MODEL_NAME = "BAAI/bge-m3"

MODEL_KWARGS = {
    "device": "cpu",
}

ENCODE_KWARGS = {
    "batch_size": 8,
    "normalize_embeddings": True,
}

# 首次调用时加载模型，后续复用同一实例
@cache
def get_embeddings() -> Embeddings:

    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs=MODEL_KWARGS,
        encode_kwargs=ENCODE_KWARGS,
    )
