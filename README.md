# RAG LangChain · Markdown 文档问答

这是一个基于 LangChain 的检索增强生成（RAG）示例。项目用较短的**子文档**匹配问题，再取回对应的**父文档**，让模型结合整段正文回答并标注资料编号。

默认知识库是 [Python 的安装和环境设置](data/Python%20的安装和环境设置.md)。可以先用“怎样退出 conda？”观察检索结果，再配置 DeepSeek 体验完整问答。

## 快速开始

项目使用 Python 3.12 和 uv。以下 PowerShell 命令均在项目根目录执行。

### 1. 安装依赖并预览切片

```powershell
uv sync
uv run python test/test_main.py --split-only
```

打开生成的 `test/chunks_preview.md`，可以查看每个子文档的章节路径、正文、字符数和 ID。此步骤无需下载模型或配置 API 密钥。

### 2. 在本地检索

```powershell
uv run python test/test_main.py --query "怎样退出 conda？"
```

首次运行需要联网下载向量模型和重排模型，之后使用本地缓存。两个模型默认在 CPU 上运行。脚本会重新生成切片预览，并在终端打印两组排名。

- **向量召回**按余弦距离排序，距离越小越相关。
- **重排**按模型分数排序，分数越高越相关。可通过“原召回第几名”对照排名变化。

这个脚本只展示子文档检索结果，无需 DeepSeek 密钥。

### 3. 配置密钥并运行完整问答

如果根目录还没有 `.env`，用 [.env.example](.env.example) 创建一份。

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
```

在本机 `.env` 的 `DEEPSEEK_API_KEY=` 后填入密钥，也可以通过同名系统环境变量提供。请勿将真实密钥写入示例文件或提交到仓库。

**数据说明**：生成回答时，程序会将问题和命中的父文档正文发送给 DeepSeek。处理敏感文档时，可以只运行前两步。

```powershell
uv run python -m rag_langchain.main
```

主程序默认提问“如果我电脑上有多个conda怎么办”，依次打印切分和检索数量、命中的父文档及最终回答。回答中的 `[1]`、`[2]` 对应终端打印的父文档编号。

## 父子文档如何关联

```mermaid
flowchart TD
    A[Markdown 文件] --> B[按标题划分父文档]
    B --> C[InMemoryStore 保存父文档]
    B --> D[递归切分并附加章节路径]
    D --> E[BGE-M3 向量化后存入 Chroma]
    Q[用户问题] --> F[召回最多 10 个子文档]
    E --> F
    F --> G[重排保留前 3 个子文档]
    G --> H[按排名去重 parent_id]
    H --> I[批量回查父文档]
    C --> I
    I --> J[DeepSeek 根据问题和正文生成回答]
```

父文档包含当前标题到下一个标题之间的非空正文。遇到下级标题也会新建分段，标题层级保存在 `section_path` 中。子文档继承父文档的 `parent_id`，并在切分后把章节路径加到正文前，帮助检索模型理解片段所属的主题。

例如，重排前三名依次是 `A2`、`A3`、`B1`，其中前两条来自同一父文档 `A`。程序按首次出现的顺序取回 `A` 和 `B`，每份正文只发送一次。

父文档和向量索引都保存在内存中，程序退出后释放。修改 Markdown 后重新运行即可重建索引。

## 常用配置

| 调整项 | 当前默认值 | 代码位置 |
| --- | --- | --- |
| 完整问答的文档和问题 | 单个 Markdown 文件、固定的 `query` | [main.py](src/rag_langchain/main.py) |
| 预览与检索脚本的文档 | `SOURCE` 指定的示例文件 | [test_main.py](test/test_main.py) |
| 子文档切分 | 正文最多 800 字符，重叠上限 60 字符，章节前缀另计 | [splitter.py](src/rag_langchain/chunks/splitter.py) |
| 向量模型 | `BAAI/bge-m3` | [embedding.py](src/rag_langchain/models/embedding.py) |
| 重排模型与保留数量 | `BAAI/bge-reranker-v2-m3`，`TOP_N = 3` | [rerank.py](src/rag_langchain/models/rerank.py) |
| 生成模型 | `deepseek-flash` | [llm.py](src/rag_langchain/models/llm.py) |
| 回答格式和引用要求 | 中文回答，按资料编号引用 | [prompt.py](src/rag_langchain/generation/prompt.py) |

要让两个入口使用同一份新文档，请同时修改 `main.py` 中的加载路径和 `test/test_main.py` 中的 `SOURCE`。命令行参数 `--query` 只影响检索脚本。
