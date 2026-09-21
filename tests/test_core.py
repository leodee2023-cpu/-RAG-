import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from campus_rag.api import create_app
from campus_rag.config import ROOT, Settings
from campus_rag.data import normalized, read_jsonl, sample_by_group
from campus_rag.evaluation import metrics
from campus_rag.generation import build_context, parse_claims, answer
from campus_rag.retrieval import BM25, rrf, tokenize


def test_bm25_ranks_rare_policy_terms():
    bm = BM25(["研究生申请休学手续", "研究生奖学金评定奖励", "交通违章处罚规定"])
    assert bm.search("奖学金评定", 3)[0][0] == 1
    assert bm.search("qwertyxyz", 3) == []


def test_tokenizer_preserves_numbers_and_english():
    assert "2025" in tokenize("2025年CET6")
    assert "cet6" in tokenize("2025年CET6")
    assert "休学" in tokenize("休学申请")


def test_rrf_unifies_duplicates_without_mixing_raw_scores():
    dense, sparse = [(0,.9),(1,.8)], [(1,100),(2,80)]
    assert rrf(dense, sparse, .5)[0][0] == 1
    assert len(rrf(dense, sparse, .5)) == 3
    assert [i for i,_ in rrf(dense,sparse,1)] == [0,1]
    assert [i for i,_ in rrf(dense,sparse,0)] == [1,2]


def test_metric_definitions_and_duplicate_results():
    m = metrics(["wrong","correct","correct"], ["correct"], 3)
    assert m["recall@3"] == 1
    assert m["mrr@3"] == .5
    assert m["ndcg@3"] == pytest.approx(1/1.5849625007)
    assert metrics([], ["correct"], 3)["mrr@3"] == 0
    assert metrics(["a"], ["a","b"], 1)["recall@1"] == .5
    with pytest.raises(ValueError):
        metrics([], [], 3)


@pytest.mark.parametrize("raw", [
    '{"answerable":true,"claims":[]}',
    '{"answerable":true,"claims":[{"text":"a","citations":[9]}]}',
    '{"answerable":true,"claims":[{"text":"a","citations":[true]}]}',
    '{"answerable":"true","claims":[]}',
    '{"answerable":true,"claims":[{"text":"a","citations":[]}]}',
    'not-json',
])
def test_invalid_citations_are_not_silently_accepted(raw):
    with pytest.raises((ValueError, TypeError)):
        parse_claims(raw, 3)


def test_valid_json_and_refusal():
    assert parse_claims('```json\n{"answerable":true,"claims":[{"text":"说明","citations":[1]}]}\n```',1)["answerable"]
    assert not parse_claims('{"answerable":false}',3)["answerable"]


def test_context_budget_matches_visible_citations():
    hits = [{"text":"教务规定。"*100,"source":"a.pdf","chunk_index":i} for i in range(5)]
    context, visible = build_context(hits, 250)
    assert len(context) <= 250
    assert len(visible) == 1
    assert visible[0]["citation"] == "[1]"
    assert visible[0]["context_text"] in context


def test_split_manifest_and_positive_membership():
    splits = {s:read_jsonl(ROOT/f"data/splits/{s}.jsonl") for s in ["train","dev","test"]}
    corpus = {d["id"]:d for d in read_jsonl(ROOT/"data/processed/corpus.jsonl")}
    for a,b in [("train","test"),("train","dev"),("dev","test")]:
        assert not {r["group_id"] for r in splits[a]} & {r["group_id"] for r in splits[b]}
        assert not {normalized(r["query"]) for r in splits[a]} & {normalized(r["query"]) for r in splits[b]}
    for rows in splits.values():
        for row in rows:
            assert row["relevant_ids"]
            assert all(corpus[i]["group_id"] == row["group_id"] for i in row["relevant_ids"])


def test_negative_mining_never_selects_positive_or_heldout():
    path=ROOT/"data/training/hard_negatives.jsonl"
    if not path.exists():
        pytest.skip("需要先执行 mine")
    corpus = {d["id"]:d for d in read_jsonl(ROOT/"data/processed/corpus.jsonl")}
    groups = {r["group_id"] for r in read_jsonl(ROOT/"data/splits/train.jsonl")}
    for row in read_jsonl(path):
        assert not set(row["negative_ids"]) & set(row["relevant_ids"])
        assert all(corpus[i]["group_id"] in groups and corpus[i]["group_id"]!=row["group_id"] for i in row["negative_ids"])


def test_sample_is_deterministic_and_diverse():
    rows=[{"group_id":str(i//3),"id":i} for i in range(30)]
    first=sample_by_group(rows,10,1)
    assert first == sample_by_group(rows,10,1)
    assert len({r["group_id"] for r in first}) == 10


class FakeRetriever:
    docs = [1,2,3]
    def search(self, query, mode, k):
        return {"query":query,"mode":mode,"hits":[],"candidate_count":0,"timings_ms":{"recall":1,"rerank":0,"total":1}}


@pytest.fixture
def client():
    return TestClient(create_app(Settings(), FakeRetriever()))


def test_api_health_and_frontend(client):
    assert client.get("/api/health").json()["corpus_chunks"] == 3
    assert client.get("/api/health").json()["service"] == "campus-rag"
    assert "知章" in client.get("/").text


@pytest.mark.parametrize("payload", [
    {"query":" "}, {"query":""}, {"query":"a","top_k":100},
    {"query":"a","mode":"shell"}, {"query":"a","key":"secret"},
])
def test_api_rejects_invalid_inputs(client,payload):
    assert client.post("/api/search",json=payload).status_code == 422


def test_api_search_has_stable_shape(client):
    response = client.post("/api/search",json={"query":"休学"})
    assert response.status_code == 200
    assert response.json()["hits"] == []


def test_low_score_refuses_without_calling_generator(monkeypatch,tmp_path):
    import campus_rag.generation as generation
    monkeypatch.setattr(generation,"ROOT",tmp_path)
    def fail(*args):
        raise AssertionError("不应调用生成模型")
    monkeypatch.setattr(generation,"complete",fail)
    result={"query":"天气", "mode":"rerank", "hits":[{"text":"一段足够长的教务文本。"*20,"source":"a.pdf","chunk_index":0,"score":.01}],"timings_ms":{"total":2}}
    assert generation.answer(Settings(rerank_threshold=.1), result)["refused"]


def test_upstream_failure_is_explicit_fallback(monkeypatch,tmp_path):
    import campus_rag.generation as generation
    monkeypatch.setattr(generation,"ROOT",tmp_path)
    def fail(*args):
        raise TimeoutError("sensitive-detail")
    monkeypatch.setattr(generation,"complete",fail)
    result={"query":"休学", "mode":"rerank", "hits":[{"text":"学生申请休学需要办理手续。"*20,"source":"a.pdf","chunk_index":0,"score":.9}],"timings_ms":{"total":2}}
    output=generation.answer(Settings(generation_provider="ollama"),result)
    assert output["generation_mode"] == "fallback_extractive"
    assert "sensitive-detail" not in json.dumps(output)
    assert not output["citation_ids_valid"]


@pytest.mark.parametrize("status,code,expected", [
    (400,"Arrearage","余额或配额不足"),
    (401,"InvalidApiKey","认证或权限不足"),
    (429,"RateLimit","限流"),
    (503,"InternalError","HTTP 503"),
])
def test_provider_errors_are_actionable_and_redacted(monkeypatch, status, code, expected):
    import io
    import urllib.error
    import campus_rag.generation as generation
    monkeypatch.setenv("RAG_TEST_KEY", "dummy-test-key")
    def fail(*args, **kwargs):
        body=json.dumps({"error":{"code":code,"message":"sensitive-provider-detail"}}).encode()
        raise urllib.error.HTTPError("https://example.invalid",status,"error",{},io.BytesIO(body))
    monkeypatch.setattr(generation.urllib.request,"urlopen",fail)
    with pytest.raises(generation.GenerationUnavailable) as captured:
        generation.complete(Settings(generation_provider="openai-compatible",api_base="https://example.invalid",api_key_env="RAG_TEST_KEY"),"test","[1] evidence")
    assert expected in str(captured.value)
    assert "sensitive-provider-detail" not in str(captured.value)
    assert "dummy-test-key" not in str(captured.value)


def test_busy_inference_returns_429_and_releases_slot():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    entered, release = threading.Event(), threading.Event()
    class BlockingRetriever(FakeRetriever):
        def search(self, *args):
            entered.set()
            assert release.wait(timeout=5)
            return super().search(*args)
    client=TestClient(create_app(Settings(),BlockingRetriever()))
    with ThreadPoolExecutor(max_workers=1) as pool:
        first=pool.submit(client.post,"/api/search",json={"query":"休学"})
        try:
            assert entered.wait(timeout=5)
            busy=client.post("/api/search",json={"query":"奖学金"})
            assert busy.status_code == 429
            assert busy.headers["Retry-After"] == "2"
        finally:
            release.set()
        assert first.result(timeout=5).status_code == 200
    assert client.post("/api/search",json={"query":"休学"}).status_code == 200
