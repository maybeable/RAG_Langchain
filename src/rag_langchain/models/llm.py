import os
from functools import cache

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

MODEL_NAME = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"


@cache
def get_llm() -> ChatOpenAI:
    """从系统环境变量或项目的 .env 加载生成模型配置。"""
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError("请在环境变量或 .env 中设置 DEEPSEEK_API_KEY。")

    return ChatOpenAI(
        model=MODEL_NAME,
        base_url=BASE_URL,
        api_key=api_key,
        extra_body={"thinking": {"type": "disabled"}},
        timeout=60,
        max_retries=0,
    )
