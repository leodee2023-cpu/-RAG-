# 知章 · Campus RAG

基于原教务问答项目升级的、可运行和可复现实验的 RAG 系统。包括 **BGE 难负样本对比学习、FAISS + BM25 混合召回、加权 RRF、Cross-Encoder 重排、带引用的受限生成、FastAPI 和演示页面**。

## 立即演示

本机双击 `start-demo.cmd`，打开 <http://127.0.0.1:8765>；接口文档 <http://127.0.0.1:8765/docs>。

当前默认使用 **Ollama 本地 Qwen3-4B**，已复用 F 盘原有模型权重，在 RTX 4060 Laptop 上实际运行，6 条真实问答与拒答检查重新通过，不需要付费 API。原 Qwen3-Max 接口曾返回 `Arrearage`（欠费），配置入口仍保留，但不再阻塞默认演示。没有生成服务时也可用明确标注的 `extractive` 证据摘录模式。首次加载模型较慢，CPU 重排也比纯检索明显更慢，页面允许切换策略。启动脚本会复用相邻 PaperTrail 项目的本地模型启动器；换电脑请按自己的 Ollama 安装与模型路径配置。

## 本次升级了什么

| 原项目的情况 | 新实现 |
|---|---|
| 分散脚本、相对路径和硬编码设备 | 统一 Python 包、配置文件、CLI、CPU 可运行环境 |
| 从用于训练的正样本池抽题评测，存在泄漏风险 | 先按证据组隔离 train/dev/test，再挖负例、训练与评测 |
| 单纯依赖原始位置找正负片段 | 稳定证据 ID、多正例、同组及 held-out 证据排除 |
| 微调过程难以复现 | 明确 InfoNCE 实现、训练日志、种子、参数及数据指纹 |
| 固定融合权重 | 独立开发集选择 RRF 权重，保留固定权重基线 |
| 缓存可能错配模型，依赖旧 pickle | 模型与语料指纹校验、NPY 安全读取、重建 FAISS |
| 只有命令行回答 | 可切换策略的网页、编号证据、阶段耗时、请求 trace |
| 缺少统一对比 | 同一测试题集的 8 组检索实验、Recall/MRR/nDCG、CPU 延迟 |

原始 `01_dataset_factory` 至 `05_evaluation` 保留供对照；新功能统一使用 `campus_rag`，不要把旧评测脚本当成本次实验入口。

## 流程

```mermaid
flowchart LR
  A[手册清洗与原始分块] --> B[稳定 ID / 证据组 / 去重]
  B --> C[训练 / 开发 / 测试问题隔离]
  C --> D[训练集难负样本挖掘]
  D --> E[BGE 对比学习微调]
  B --> F[完整知识库]
  E --> G[FAISS 向量检索]
  F --> G
  F --> H[BM25 关键词检索]
  G --> I[加权 RRF 去重融合]
  H --> I
  I --> J[BGE Cross-Encoder 重排]
  J --> K[Top 3 证据与上下文预算]
  K --> L[Qwen / Ollama 受限生成]
  L --> M[结构与引用编号校验 / 拒答 / 失败降级]
```

## 实际实验结果

433 个文档片段；原 1,299 条问题去重后 1,281 条，按证据组隔离为训练 904 / 开发 192 / 测试 185。固定抽取 100 条测试题，覆盖 59 个测试证据组；融合权重仅用 60 条开发题选择。

| 方法 | Recall@3 | MRR@3 | nDCG@3 | 检索 P50 |
|---|---:|---:|---:|---:|
| BM25 | 88.5% | 0.7967 | 0.8183 | 1.4 ms |
| 原始 BGE 向量检索 | 81.5% | 0.6533 | 0.6943 | 11.9 ms |
| 微调 BGE 向量检索 | 85.0% | 0.7267 | 0.7583 | 12.2 ms |
| 微调 BGE + BM25 融合 | 88.5% | 0.8033 | 0.8218 | 13.6 ms |
| 微调 BGE + BM25 + 重排 | 95.0% | 0.8967 | 0.9097 | 12,694.0 ms |

微调使纯向量检索 MRR@3 从 0.6533 到 0.7267；完整链路相对原始纯向量 Recall@3 提高 13.5 个百分点。**不是所有组合都提升**：微调前后的完整重排链路在本次题集指标相同；微调融合 Recall@3 低于未微调融合，但 MRR@3 更高。重排有明显 CPU 延迟代价，不能把上述毫秒级纯检索延迟写成端到端问答延迟。

完整表格：[实验报告](reports/test-retrieval.md)。原始逐题结果：`artifacts/evaluation/test.json`。这些是手册合成问题的离线检索指标，不代表线上问答准确率、人工满意度或幻觉率；标签可能没有覆盖其他同样正确的证据。

## 从头复现

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item config/example.json config/local.json
# 配置模型 ID 或本地模型目录；需要联网下载模型时缓存默认在项目 .cache 下
.\.venv\Scripts\python.exe -m campus_rag prepare
.\.venv\Scripts\python.exe -m campus_rag index
.\.venv\Scripts\python.exe -m campus_rag mine
.\.venv\Scripts\python.exe -m campus_rag train --steps 80 --batch-size 8
.\.venv\Scripts\python.exe -m campus_rag evaluate --limit 100
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m campus_rag serve --port 8765
```

本机 `.venv` 复用了 E 盘 Anaconda 的系统包；换电脑时建议按上述命令创建独立环境。全部新模型、日志、索引、训练结果均在本项目的 F 盘目录。已有 C 盘模型缓存只读复用，没有把新模型下载到 C 盘。

### 数据隔离和训练

- 相同片段、相邻片段较长的重叠、重复问题及多正例关系归为同一个连通证据组，再以固定种子分组切分；避免同一道题或明显重叠证据跨集合。尚未进行人工语义去重。
- 知识库仍包含完整手册，测试时可检索测试章节；隔离的是训练监督与训练负例，而不是删除测试知识。
- 每条训练问题挖 2 个难负例，排除正例、同证据组、开发及测试证据组。
- 使用归一化 embedding，带检索指令的 query，与显式负例及 batch 内负例计算多正例 InfoNCE；温度 0.05，屏蔽同组非正例，避免把已知重复证据当成负例。
- 本次 CPU 训练 80 steps、batch size 8、学习率 2e-5、10% warmup + cosine、梯度裁剪 1.0；约 523 秒，实际覆盖 473 个不同训练问题，不是完整训练多轮。详见 `artifacts/training/run.json`。

### 检索与生成

- BGE-small-zh-v1.5 + FAISS IndexFlatIP：归一化内积等价于余弦相似度；当前小知识库为精确检索，不冒称近似索引性能。
- BM25 使用确定性的中文单字 + 双字词元、英文数字词元；这是当前实现口径，并非原脚本的 jieba 分词。
- 每路召回 10 条，合并去重最多 20 条。RRF 为 `w/(60+rank_dense)+(1-w)/(60+rank_bm25)`；不直接相加两类不可比的原始分数。
- BGE-reranker-v2-m3 联合编码问题与候选，排序后取 3 条；sigmoid 分数不是经过校准的正确率。
- 最多 5,000 字符上下文；回答以 JSON claims + citations 输出，服务端检查类型、条目数和证据编号边界。
- **引用编号有效不等于内容被证据支持**，还需要人工或独立语义评测。原文未保留可靠页码，因此显示真实片段号，不伪造 PDF 页码。
- 生成模型判定证据不足时拒答；支持重排阈值拒答，但默认阈值 0，尚未标定。上游异常则明确显示“证据摘录”，不会伪装成成功生成。
- 可选 `extractive`、`ollama`、`openai-compatible` 三种生成方式；网络生成会将当前问题及选中证据发送给配置的服务商，请勿用于未获授权的内部资料。

## 项目入口

| 文件 | 作用 |
|---|---|
| `campus_rag/data.py` | 语料解析、证据组隔离、数据指纹 |
| `campus_rag/training.py` | 难负例挖掘、对比学习、模型保存 |
| `campus_rag/retrieval.py` | BM25 / BGE / FAISS / RRF / rerank |
| `campus_rag/evaluation.py` | 开发集调权、检索消融及延迟实验 |
| `campus_rag/generation.py` | 受限生成、证据引用、拒答和降级 |
| `campus_rag/api.py`、`web/index.html` | 本地 API 与演示界面 |
| `tests/test_core.py` | 隔离、指标、引用和接口的自动测试 |
| `docs/INTERVIEW_GUIDE.md` | 面试演示、技术问答及项目表述 |

此次基于本机已有的 GitHub 仓库克隆（原始提交 `d505ac5`）在独立分支 `feat/reproducible-rag` 开发。GitHub 网络连接暂不可用，未确认远端最新提交，也未提交或推送。原开发目录未覆盖。
