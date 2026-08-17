# FundamentLens

基本面研究助手（value-investing research assistant）。P1 是一个跑在 **SEC 财报** 上的 RAG 检索问答管线。

> 定位是「研究辅助」，不是「选股/荐股」——避免触及投资建议的合规红线。

---

## 什么是脚手架（scaffolding）

脚手架 = 把房子先立起来的**空框架**，里面每个房间的门牌、水管接口都定好了，但暂时是空的：

1. **目录结构**——代码该放哪、数据该放哪，一眼清楚。
2. **每个模块的固定接口**——7 个 stage 各管一件事，`base.py` 里用抽象类定死「输入/输出长什么样」。
3. **一条能跑通的最小链**——从「读文件 → 切块 → 编码 → 存库 → 检索 → 重排 → 生成」全流程空转起来，证明接口对得上。
4. **配置 + 依赖清单**——`.yaml` 决定「用哪个实现」，`requirements.txt` 决定「装什么」。

现在它跑的是**最省事的假实现**（哈希编码、Mock 生成器），目的只有一个：**先把整条链跑通**。之后每一周往对应的房间里填真实现，填的时候只动那一间，不碰其他。

---

## 架构：7 个可拆卸的 stage

```
读财报  →  切块  →  向量化  →  存库  →  检索  →  重排  →  生成
Loader   Chunker  Embedder   Store   Retriever  Reranker  Generator
```

| Stage | 现在（假/零依赖） | 以后换（真） |
|-------|------------------|-------------|
| Loader | `LocalTextLoader` 读本地 txt | `SecEdgarLoader` / `download_10k.py` |
| Chunker | `FixedSizeChunker` | 语义切块 / 按章节切 |
| Embedder | `HashEmbedder`（哈希占位） | `OpenAIEmbedder` / `sentence-transformers` |
| Store | `FaissStore`（内存） | pgvector 持久化 |
| Retriever | `DenseRetriever` | `HybridRetriever`（BM25 + 向量） |
| Reranker | `PassthroughReranker` | cross-encoder 重排 |
| Generator | `MockGenerator`（回显片段） | `OpenAIGenerator`（真 LLM） |

**换实现 = 改 `config/pipeline.yaml` 里对应行的 `type`，代码一行不用动。** 这就是「好增减功能」的来源：接口不变，实现随便换。

---

## 目录结构

```
FundamentLens/
├── config/pipeline.yaml      # 管线接线（核心！换实现只改这里）
├── fundamentlens/           # Python 包（注意：包名全小写）
│   ├── models.py             # Document / Chunk / SearchResult 数据结构
│   ├── config.py             # REGISTRY：字符串名 -> 类；build_stage()
│   ├── pipeline.py           # RAGPipeline：把 7 个 stage 串起来
│   ├── cli.py                # 命令行入口
│   └── stages/
│       ├── base.py           # 7 个抽象接口（契约）
│       ├── loader.py  chunker.py  embedder.py  store.py
│       ├── retriever.py  reranker.py  generator.py
├── scripts/download_10k.py   # 从 SEC EDGAR 下载 10-K
├── data/                     # 财报文本（sample 是占位，真数据 .gitignore 排除）
├── tests/test_smoke.py       # 冒烟测试（无 API key 可跑）
└── requirements.txt
```

---

## 快速开始（当前 = 零依赖跑通）

```bash
cd F:\111文件\ai项目\FundamentLens

# 1) 建环境（Miniconda，Python 3.12）
conda create -n FundamentLens python=3.12 -y
conda activate FundamentLens

# 2) 装核心依赖（只要三个）
pip install numpy faiss-cpu pyyaml

# 3) 冒烟测试：建索引 + 提问一条龙
python tests/test_smoke.py

# 或者手动两步：
python -m fundamentlens ingest
python -m fundamentlens ask "How does Apple make money?"
```

看到 `ingested N chunks` 和一段 `[top-1 | ...]` 的回显，就说明**整条链通了**。

---

## 下一步（按周解锁，只动对应一间房）

- **W1**：真数据——`python scripts/download_10k.py --ticker AAPL`（SEC EDGAR，免费合法）。
- **W1/W2**：真编码 + 真生成——装 `openai`，`export OPENAI_API_KEY=...`，把 `config/pipeline.yaml` 里 `embedder`/`generator` 换成 `OpenAIEmbedder` / `OpenAIGenerator`。
- **W3**：混合检索——装 `rank-bm25`，用 `HybridRetriever` 把 BM25 词法 + 向量语义合起来。
- **W4**：持久化——`store` 换 pgvector，别每次都重跑索引。

每填一间房 = 简历上多一句能讲清的话。
