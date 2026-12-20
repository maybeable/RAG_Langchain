from langchain_huggingface import HuggingFaceEmbeddings


MODEL_NAME = "BAAI/bge-small-zh-v1.5"

MODEL_KWARGS = {
    "device": "cpu",
}

ENCODE_KWARGS = {
    "batch_size": 32,
    "normalize_embeddings": True,
}


def get_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs=MODEL_KWARGS,
        encode_kwargs=ENCODE_KWARGS,
    )