# Markdown 父子文档检索

程序将 Markdown 按标题拆成完整章节，父文档放在 LangChain 的 `InMemoryStore` 中。
每章再切成子文档，使用 BGE-M3 向量化后存进内存 Chroma。每次启动会重新构建索引，修改原文后重新运行即可。

## 运行

在项目根目录执行 `uv sync` 安装依赖。首次运行检索时需要下载本地向量和重排模型。

```powershell
uv run python test/test_main.py --split-only
uv run python test/test_main.py --query "怎样退出 conda？"
uv run python -m rag_langchain.main
```

- 第一条命令只生成 `test/chunks_preview.md`，可检查正文和章节切分。
- 第二条命令生成预览并打印召回与重排结果，无需调用生成模型。
- 第三条命令运行完整问答流程。请先在本机 `.env` 配置 `DEEPSEEK_API_KEY`，生成时会将问题和命中的父文档正文发送给 DeepSeek。

## 检索流程

默认示例文档是 `data/Python 的安装和环境设置.md`。
切分配置和逻辑集中在 [chunks/splitter.py](src/rag_langchain/chunks/splitter.py)，
默认每个子切片最多 800 字符，重叠上限 60 字符，切分后再附加章节路径。

向量检索先召回 10 条子切片，重排保留前 3 条。程序按排名提取并去重 `parent_id`，
回查对应的完整章节后交给生成模型。命中同一章的多个子切片只返回一份父文档。

## 测试

```powershell
uv run pytest -p no:cacheprovider -q test
```

测试使用内存集合和模拟模型，无需提供 API 密钥。
