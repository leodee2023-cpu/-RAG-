"""仅本地绑定的 FastAPI 演示服务，推理并发有界，所有错误显式返回。"""
from __future__ import annotations

import json
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from .config import ROOT, Settings
from .generation import answer
from .retrieval import Retriever


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["bm25", "dense", "hybrid", "rerank"] = "rerank"
    top_k: int = Field(default=3, ge=1, le=10)


def create_app(settings: Settings | None = None, retriever=None) -> FastAPI:
    settings = settings or Settings.load()
    service = retriever or Retriever(settings)
    inference_slots = threading.BoundedSemaphore(1)
    app = FastAPI(title="Campus RAG", version="0.2.0", description="中文教务知识库：双路召回、RRF、交叉编码器重排、证据引用与可复现评测")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "web/index.html")

    @app.get("/api/health")
    def health():
        return {"service": "campus-rag", "version": "0.2.0", "status": "ok", "corpus_chunks": len(service.docs), "generation_provider": settings.generation_provider, "generation_model": settings.generation_model, "embedding_model": settings.embedding_model.replace("\\", "/").split("/")[-1], "rerank_threshold": settings.rerank_threshold, "device": settings.device, "dense_weight": settings.dense_weight}

    def run(request: QueryRequest, generate: bool):
        if not request.query.strip():
            raise HTTPException(422, "问题不能为空白")
        if request.top_k > settings.recall_k:
            raise HTTPException(422, "top_k 不得超过配置的 recall_k")
        if not inference_slots.acquire(blocking=False):
            raise HTTPException(429, "当前模型正在处理请求，请稍后重试", headers={"Retry-After": "2"})
        try:
            result = service.search(request.query, request.mode, request.top_k)
            return answer(settings, result) if generate else result
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except Exception as error:
            raise HTTPException(503, f"模型或索引尚不可用：{type(error).__name__}，请查看本地配置") from error
        finally:
            inference_slots.release()

    @app.post("/api/search")
    def search(request: QueryRequest):
        return run(request, False)

    @app.post("/api/ask")
    def ask(request: QueryRequest):
        return run(request, True)

    @app.get("/api/evaluation")
    def evaluation():
        path = ROOT / "artifacts/evaluation/test.json"
        if not path.exists():
            return {"ready": False, "message": "尚未完成本地评测"}
        report = json.loads(path.read_text(encoding="utf-8"))
        return {"ready": True, **{k:v for k,v in report.items() if k not in {"per_query", "query_ids", "calibration"}}}

    return app
