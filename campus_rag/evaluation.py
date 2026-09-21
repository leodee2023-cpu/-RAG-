"""统一候选预算、同一 held-out 问题集的检索消融；独立开发集选择融合权重。"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .config import ROOT, Settings, save_json
from .data import read_jsonl, sample_by_group
from .retrieval import Retriever, rrf


def metrics(retrieved: list[str], relevant: list[str], k: int) -> dict[str, float]:
    gold = set(relevant)
    if not gold:
        raise ValueError("评测相关证据不能为空")
    ranked = list(dict.fromkeys(retrieved))[:k]
    matches = [int(i in gold) for i in ranked]
    first = next((1/(i+1) for i, hit in enumerate(matches) if hit), 0.0)
    dcg = sum(hit/math.log2(i+2) for i, hit in enumerate(matches))
    ideal = sum(1/math.log2(i+2) for i in range(min(k, len(gold))))
    return {f"recall@{k}": sum(matches)/len(gold), f"mrr@{k}": first, f"ndcg@{k}": dcg/ideal}


def evaluate(settings: Settings, split: str = "test", limit: int = 100, include_rerank: bool = True) -> dict:
    if split not in {"dev", "test"} or limit < 1:
        raise ValueError("评测 split 只能为 dev/test，limit 必须为正")
    examples = sample_by_group(read_jsonl(ROOT / f"data/splits/{split}.jsonl"), limit, settings.seed)
    dev = sample_by_group(read_jsonl(ROOT / "data/splits/dev.jsonl"), 60, settings.seed)
    outputs: dict[str, list[dict]] = {}
    calibration = {}
    models = [("base", settings.base_model)]
    finetuned = ROOT / "artifacts/models/bge-campus"
    if (finetuned / "model.safetensors").exists():
        models.append(("finetuned", str(finetuned)))
    for name, path in models:
        print(f"Building/evaluating {name}", flush=True)
        retriever = Retriever(settings, path)
        retriever.build_index()
        vectors = retriever.encode_queries([r["query"] for r in examples])
        dev_vectors = retriever.encode_queries([r["query"] for r in dev])
        trials = []
        for weight in (.3, .5, .7):
            scores = []
            for row, vec in zip(dev, dev_vectors):
                ranked = rrf(retriever.dense_search(vec, settings.recall_k), retriever.bm25.search(row["query"], settings.recall_k), weight, settings.rrf_k)
                scores.append(metrics([retriever.docs[i]["id"] for i, _ in ranked], row["relevant_ids"], 3)["mrr@3"])
            trials.append({"dense_weight": weight, "dev_mrr@3": float(np.mean(scores))})
        winner = max(trials, key=lambda x: x["dev_mrr@3"])
        weight = winner["dense_weight"]
        calibration[name] = {"trials": trials, "selected_weight": weight, "dev_query_ids": [r["id"] for r in dev]}
        methods = [f"{name}_dense", f"{name}_hybrid"]
        if name == "base":
            methods.insert(0, "bm25")
        # 保留原实现 0.7 权重基线，以便区分新权重与 BGE 微调本身的影响。
        if name == "base":
            methods.append("base_hybrid_fixed_0.7")
        if include_rerank:
            methods.append(f"{name}_hybrid_rerank")
        for method in methods:
            outputs[method] = []
        # 单请求预热，计时包含 query 编码/检索/重排，索引建立单独排除。
        retriever.encode_queries([examples[0]["query"]])
        for index, (row, vec) in enumerate(zip(examples, vectors)):
            start = time.perf_counter()
            encoded = retriever.encode_queries([row["query"]])[0]
            dense = retriever.dense_search(encoded, settings.recall_k)
            dense_ms = (time.perf_counter()-start)*1000
            start = time.perf_counter()
            sparse = retriever.bm25.search(row["query"], settings.recall_k)
            sparse_ms = (time.perf_counter()-start)*1000
            start = time.perf_counter()
            hybrid = rrf(dense, sparse, weight, settings.rrf_k)
            hybrid_ms = dense_ms+sparse_ms+(time.perf_counter()-start)*1000
            ranking = {"bm25": (sparse, sparse_ms), f"{name}_dense": (dense, dense_ms), f"{name}_hybrid": (hybrid, hybrid_ms), "base_hybrid_fixed_0.7": (rrf(dense, sparse, .7, settings.rrf_k), hybrid_ms)}
            if include_rerank:
                if index == 0:
                    retriever.rerank(row["query"], hybrid[:1])
                start = time.perf_counter()
                reranked = retriever.rerank(row["query"], hybrid)
                ranking[f"{name}_hybrid_rerank"] = (reranked, hybrid_ms+(time.perf_counter()-start)*1000)
            for method in methods:
                ranked, elapsed = ranking[method]
                ids = [retriever.docs[i]["id"] for i, _ in ranked]
                measure = {key: value for k in (1, 3, 5, 10) for key, value in metrics(ids, row["relevant_ids"], k).items()}
                outputs[method].append({"query_id": row["id"], "query": row["query"], "relevant_ids": row["relevant_ids"], "retrieved_ids": ids, "scores": [float(s) for _, s in ranked], "latency_ms": round(elapsed, 2), **measure})
            if (index+1) % 10 == 0:
                print(f"{name}: {index+1}/{len(examples)}", flush=True)
                save_json(ROOT / f"artifacts/evaluation/{split}-progress.json", {"model": name, "completed": index+1, "total": len(examples)})
        del retriever
        gc.collect()
    summary = {}
    for method, rows in outputs.items():
        keys = [k for k in rows[0] if "@" in k]
        summary[method] = {k: round(float(np.mean([r[k] for r in rows])), 6) for k in keys}
        summary[method].update({"latency_p50_ms": round(float(np.percentile([r["latency_ms"] for r in rows], 50)), 2), "latency_p95_ms": round(float(np.percentile([r["latency_ms"] for r in rows], 95)), 2)})
    result = {"split": split, "query_count": len(examples), "query_ids": [r["id"] for r in examples], "group_count": len({r["group_id"] for r in examples}), "seed": settings.seed, "corpus_chunks": len(read_jsonl(ROOT / "data/processed/corpus.jsonl")), "split_manifest": json.loads((ROOT / "data/splits/manifest.json").read_text(encoding="utf-8")), "recall_k_per_lane": settings.recall_k, "rrf_k": settings.rrf_k, "reranking": include_rerank, "device": settings.device, "threads": settings.threads, "max_seq_length": settings.max_seq_length, "calibration": calibration, "summary": summary, "per_query": outputs, "limitations": ["合成问题来源于原手册，非线上流量。", "指标以原生成证据为相关标签，其他同样正确的证据可能未标注。", "计时为串行 warm request，包含 query 编码，不含模型与索引冷启动。", "训练模型仅使用新 train；旧微调模型不参加此对比。", "未做人工语义去重及业务人员盲评。"]}
    save_json(ROOT / f"artifacts/evaluation/{split}.json", result)
    # 报告为本次实际结果，负收益同样保留。
    lines = ["# 检索消融实验", "", f"语料 {result['corpus_chunks']} 片段；{split} 集 {len(examples)} 问，覆盖 {result['group_count']} 证据组。", "", "| 方法 | Recall@3 | MRR@3 | nDCG@3 | Recall@10 | P50 ms | P95 ms |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, values in summary.items():
        lines.append(f"| {name} | {values['recall@3']:.4f} | {values['mrr@3']:.4f} | {values['ndcg@3']:.4f} | {values['recall@10']:.4f} | {values['latency_p50_ms']:.1f} | {values['latency_p95_ms']:.1f} |")
    lines += ["", "## 评测口径与边界", ""] + [f"- {note}" for note in result["limitations"]]
    lines += ["", "开发集选择的融合权重：", "", "```json", json.dumps(calibration, ensure_ascii=False, indent=2), "```"]
    report = ROOT / f"reports/{split}-retrieval.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    return {k:v for k,v in result.items() if k != "per_query"}
