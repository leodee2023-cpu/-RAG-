"""路径固定在项目根目录；模型、索引、实验和缓存默认留在项目所在盘。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    base_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cpu"
    threads: int = 4
    batch_size: int = 16
    max_seq_length: int = 384
    recall_k: int = 10
    top_k: int = 3
    dense_weight: float = 0.7
    rrf_k: int = 60
    rerank_threshold: float = 0.0
    generation_provider: str = "extractive"
    ollama_url: str = "http://127.0.0.1:11434"
    generation_model: str = "qwen3:4b"
    api_base: str = ""
    api_key_env: str = "RAG_LLM_API_KEY"
    max_context_chars: int = 5000
    seed: int = 20260920

    @classmethod
    def load(cls, path: str | Path | None = None) -> Settings:
        secret_file = ROOT / ".env"
        if secret_file.exists():
            for line in secret_file.read_text(encoding="utf-8-sig").splitlines():
                key, separator, value = line.partition("=")
                if separator and key.strip() == "RAG_LLM_API_KEY":
                    os.environ.setdefault(key.strip(), value.strip().strip('\"').strip("'"))
        path = Path(path) if path else ROOT / "config/local.json"
        values = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"未知配置项: {sorted(unknown)}")
        settings = cls(**values)
        if not 0 <= settings.dense_weight <= 1 or settings.rrf_k < 1:
            raise ValueError("dense_weight 必须在 [0,1]；rrf_k 必须为正数")
        if min(settings.top_k, settings.recall_k, settings.threads, settings.batch_size) < 1:
            raise ValueError("top_k、recall_k、threads、batch_size 必须为正数")
        if settings.top_k > settings.recall_k or settings.max_seq_length < 16:
            raise ValueError("top_k 不得大于 recall_k，max_seq_length 不得小于 16")
        if settings.generation_provider not in {"extractive", "ollama", "openai-compatible"}:
            raise ValueError("未知 generation_provider")
        if not 0 <= settings.rerank_threshold <= 1:
            raise ValueError("rerank_threshold 必须在 [0,1]")
        for key in ("base_model", "embedding_model", "reranker_model"):
            value = getattr(settings, key)
            if value.startswith(("models/", "artifacts/", "./")):
                setattr(settings, key, str((ROOT / value).resolve()))
        setup_cache()
        return settings


def setup_cache() -> None:
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(ROOT / ".cache/sentence-transformers"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
