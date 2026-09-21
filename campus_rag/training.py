"""只使用 train 标签挖掘难负样本并进行 BGE 对比学习；所有训练产物独立保存。"""
from __future__ import annotations

import hashlib
import math
import random
import time

import numpy as np

from .config import ROOT, Settings, save_json
from .data import read_jsonl, write_jsonl
from .retrieval import QUERY_PREFIX, Retriever


def mine(settings: Settings, negatives: int = 2) -> dict:
    retriever = Retriever(settings, settings.base_model)
    retriever.build_index()
    rows = read_jsonl(ROOT / "data/splits/train.jsonl")
    allowed_groups = {r["group_id"] for r in rows}
    embeddings = retriever.encode_queries([r["query"] for r in rows])
    output = []
    for row, embedding in zip(rows, embeddings):
        ranked = retriever.dense_search(embedding, len(retriever.docs))
        eligible = [retriever.docs[i] for i, _ in ranked if retriever.docs[i]["id"] not in row["relevant_ids"] and retriever.docs[i]["group_id"] != row["group_id"] and retriever.docs[i]["group_id"] in allowed_groups]
        # 排除真实正样本、同组相邻重叠以及 held-out 组，降低伪负样本和泄漏风险。
        if len(eligible) < negatives:
            raise ValueError("可用负样本不足")
        output.append({**row, "positive_id": row["relevant_ids"][0], "negative_ids": [d["id"] for d in eligible[:negatives]]})
    write_jsonl(ROOT / "data/training/hard_negatives.jsonl", output)
    result = {"samples": len(output), "negatives_per_query": negatives, "source_split": "train", "miner": "base BGE cosine similarity", "exclusions": ["all known positives", "same evidence group", "held-out groups"]}
    save_json(ROOT / "data/training/mining.json", result)
    return result


def train(settings: Settings, steps: int = 80, batch_size: int = 8, lr: float = 2e-5) -> dict:
    import torch
    from sentence_transformers import SentenceTransformer

    if steps < 1 or batch_size < 2:
        raise ValueError("steps 必须为正数，batch_size 至少为 2")
    torch.set_num_threads(settings.threads)
    torch.manual_seed(settings.seed)
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    rows = read_jsonl(ROOT / "data/training/hard_negatives.jsonl")
    docs = {d["id"]: d for d in read_jsonl(ROOT / "data/processed/corpus.jsonl")}
    model = SentenceTransformer(settings.base_model, device=settings.device, local_files_only=True)
    model.max_seq_length = settings.max_seq_length
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    output = ROOT / "artifacts/models/bge-campus"
    rng = random.Random(settings.seed)
    started = time.perf_counter()
    log = []
    query_ids = set()
    model.train()
    for step in range(steps):
        candidates = rng.sample(rows, len(rows))
        batch, groups = [], set()
        for row in candidates:
            if row["group_id"] not in groups:
                batch.append(row)
                groups.add(row["group_id"])
            if len(batch) == batch_size:
                break
        query_ids.update(r["id"] for r in batch)
        document_ids = list(dict.fromkeys([r["positive_id"] for r in batch] + [n for r in batch for n in r["negative_ids"]]))
        query_features = {k: v.to(settings.device) for k, v in model.tokenize([QUERY_PREFIX+r["query"] for r in batch]).items()}
        doc_features = {k: v.to(settings.device) for k, v in model.tokenize([docs[i]["text"] for i in document_ids]).items()}
        q = torch.nn.functional.normalize(model(query_features)["sentence_embedding"], dim=1)
        d = torch.nn.functional.normalize(model(doc_features)["sentence_embedding"], dim=1)
        logits = q @ d.T / .05
        positive_mask = torch.tensor([[idx in r["relevant_ids"] for idx in document_ids] for r in batch], dtype=torch.bool, device=settings.device)
        valid_mask = torch.tensor([[docs[idx]["group_id"] != r["group_id"] or idx in r["relevant_ids"] for idx in document_ids] for r in batch], dtype=torch.bool, device=settings.device)
        # 多正样本 InfoNCE：in-batch negatives + 显式难负样本，同组非正例不当作负例。
        loss = (torch.logsumexp(logits.masked_fill(~valid_mask, -torch.inf), dim=1) - torch.logsumexp(logits.masked_fill(~positive_mask, -torch.inf), dim=1)).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("训练 loss 非有限值")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        warmup = max(1, int(steps*.1))
        factor = (step+1)/warmup if step < warmup else .5*(1+math.cos(math.pi*(step-warmup)/max(1, steps-warmup)))
        for group in optimizer.param_groups:
            group["lr"] = lr * factor
        optimizer.step()
        record = {"step": step+1, "loss": round(float(loss.detach()), 6), "lr": optimizer.param_groups[0]["lr"]}
        log.append(record)
        if (step+1) % 10 == 0 or step == 0:
            print(record, flush=True)
    model.save_pretrained(str(output))
    result = {"base_model": settings.base_model, "output": "artifacts/models/bge-campus", "steps": steps, "batch_size": batch_size, "seed": settings.seed, "learning_rate": lr, "temperature": .05, "max_seq_length": settings.max_seq_length, "device": settings.device, "duration_seconds": round(time.perf_counter()-started, 2), "unique_training_queries_seen": len(query_ids), "training_query_ids": sorted(query_ids), "training_data_sha256": hashlib.sha256((ROOT / "data/training/hard_negatives.jsonl").read_bytes()).hexdigest(), "objective": "multi-positive InfoNCE with explicit hard negatives and in-batch negatives", "selection": "fixed training budget; no test labels or test-based checkpoint selection", "log": log}
    save_json(ROOT / "artifacts/training/run.json", result)
    return result
