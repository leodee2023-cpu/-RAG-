"""FAISS 归一化内积召回、中文 BM25、加权 RRF 与 CrossEncoder 重排。"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import ROOT, Settings, save_json
from .data import read_jsonl

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """确定性中文单字+二元词，保留英文和数字；不依赖全局分词缓存。"""
    tokens = []
    for part in _TOKEN_RE.findall(text.lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            tokens.extend(part)
            tokens.extend(part[i:i+2] for i in range(len(part)-1))
        else:
            tokens.append(part)
    return tokens


class BM25:
    """Okapi BM25，采用非负 log1p IDF，避免常见词产生负贡献。"""
    def __init__(self, texts: list[str]):
        counts = [Counter(tokenize(text)) for text in texts]
        self.length = np.array([sum(c.values()) for c in counts], dtype=np.float32)
        self.average = max(float(self.length.mean()), 1.0)
        self.postings = {}
        for index, count in enumerate(counts):
            for term, frequency in count.items():
                self.postings.setdefault(term, []).append((index, frequency))
        self.count = len(texts)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = np.zeros(self.count, dtype=np.float64)
        for term in set(tokenize(query)):
            hits = self.postings.get(term, [])
            if not hits:
                continue
            ids = np.array([i for i, _ in hits])
            tf = np.array([f for _, f in hits])
            idf = np.log1p((self.count - len(hits) + .5) / (len(hits) + .5))
            scores[ids] += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75*self.length[ids]/self.average))
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


def rrf(dense: list[tuple[int, float]], sparse: list[tuple[int, float]], weight: float, constant: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking, lane_weight in [(dense, weight), (sparse, 1-weight)]:
        if lane_weight <= 0:
            continue
        for rank, (idx, _) in enumerate(ranking, 1):
            scores[idx] = scores.get(idx, 0.0) + lane_weight/(constant + rank)
    return sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))


def model_fingerprint(model_path: str) -> str:
    path = Path(model_path)
    if not path.is_dir():
        return model_path
    payload = [str(path.resolve())]
    for file in sorted(path.rglob("*")):
        if file.is_file() and file.suffix in {".json", ".safetensors", ".bin"}:
            stat = file.stat()
            payload.append(f"{file.relative_to(path)}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("\n".join(payload).encode()).hexdigest()


class Retriever:
    def __init__(self, settings: Settings, model_path: str | None = None):
        self.settings = settings
        self.docs = read_jsonl(ROOT / "data/processed/corpus.jsonl")
        if not self.docs:
            raise ValueError("语料为空，请先执行 prepare")
        self.by_id = {d["id"]: d for d in self.docs}
        self.bm25 = BM25([d["text"] for d in self.docs])
        self.model_path = model_path or settings.embedding_model
        self.embedder = None
        self.reranker = None
        self.index = None
        self.vectors = None
        self.lock = threading.RLock()

    def _load_embedder(self):
        if self.embedder is None:
            import torch
            from sentence_transformers import SentenceTransformer
            torch.set_num_threads(self.settings.threads)
            self.embedder = SentenceTransformer(self.model_path, device=self.settings.device, local_files_only=Path(self.model_path).is_dir())
            self.embedder.max_seq_length = self.settings.max_seq_length
        return self.embedder

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        with self.lock:
            return np.asarray(self._load_embedder().encode([QUERY_PREFIX+q for q in queries], batch_size=self.settings.batch_size, normalize_embeddings=True, show_progress_bar=False), dtype="float32")

    def build_index(self) -> None:
        with self.lock:
            if self.index is not None:
                return
            import faiss
            identity = {
                "corpus": hashlib.sha256(json.dumps(self.docs, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                "model": model_fingerprint(self.model_path), "max_seq_length": self.settings.max_seq_length,
                "normalization": "l2", "schema": 1,
            }
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
            folder = ROOT / f"artifacts/indexes/{key}"
            vector_path = folder / "vectors.npy"
            manifest_path = folder / "manifest.json"
            if vector_path.exists() and manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) == identity:
                self.vectors = np.load(vector_path, allow_pickle=False)
            else:
                self.vectors = np.asarray(self._load_embedder().encode([d["text"] for d in self.docs], batch_size=self.settings.batch_size, normalize_embeddings=True, show_progress_bar=True), dtype="float32")
                folder.mkdir(parents=True, exist_ok=True)
                np.save(vector_path, self.vectors, allow_pickle=False)
                save_json(manifest_path, identity)
            if len(self.vectors) != len(self.docs) or not np.isfinite(self.vectors).all():
                raise ValueError("索引向量数量或数值非法，请重新构建")
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)
            self.index_key = key

    def dense_search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        self.build_index()
        scores, ids = self.index.search(np.asarray(vector, dtype="float32").reshape(1, -1), min(k, len(self.docs)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def rerank(self, query: str, candidates: list[tuple[int, float]]) -> list[tuple[int, float]]:
        if not candidates:
            return []
        with self.lock:
            if self.reranker is None:
                import torch
                from sentence_transformers import CrossEncoder
                torch.set_num_threads(self.settings.threads)
                self.reranker = CrossEncoder(self.settings.reranker_model, device=self.settings.device, max_length=self.settings.max_seq_length, local_files_only=Path(self.settings.reranker_model).is_dir())
            import torch
            scores = self.reranker.predict([(query, self.docs[i]["text"]) for i, _ in candidates], batch_size=4, show_progress_bar=False, activation_fn=torch.nn.Sigmoid())
        return sorted([(idx, float(score)) for (idx, _), score in zip(candidates, scores)], key=lambda pair: (-pair[1], pair[0]))

    def search(self, query: str, mode: str = "rerank", k: int | None = None) -> dict:
        if mode not in {"bm25", "dense", "hybrid", "rerank"}:
            raise ValueError("未知检索模式")
        query = query.strip()
        if not query or len(query) > 2000:
            raise ValueError("问题长度必须为 1–2000 字符")
        top_k = k or self.settings.top_k
        started = time.perf_counter()
        sparse = self.bm25.search(query, self.settings.recall_k) if mode != "dense" else []
        dense = self.dense_search(self.encode_queries([query])[0], self.settings.recall_k) if mode != "bm25" else []
        recalled = time.perf_counter()
        candidates = sparse if mode == "bm25" else dense if mode == "dense" else rrf(dense, sparse, self.settings.dense_weight, self.settings.rrf_k)
        ranked = self.rerank(query, candidates) if mode == "rerank" else candidates
        candidate_scores = dict(candidates)
        dense_scores, sparse_scores = dict(dense), dict(sparse)
        hits = [{**self.docs[i], "score": score, "recall_score": candidate_scores.get(i), "dense_score": dense_scores.get(i), "bm25_score": sparse_scores.get(i), "citation": f"[{rank}]"} for rank, (i, score) in enumerate(ranked[:top_k], 1)]
        return {"query": query, "mode": mode, "hits": hits, "candidate_count": len(candidates), "timings_ms": {"recall": round((recalled-started)*1000, 2), "rerank": round((time.perf_counter()-recalled)*1000, 2), "total": round((time.perf_counter()-started)*1000, 2)}}
