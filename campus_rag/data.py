"""语料规范化、稳定证据 ID、按相近证据与重复问题隔离训练/开发/测试。"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from .config import ROOT, save_json


def normalized(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def load_legacy_corpus(path: Path | None = None) -> list[dict]:
    path = path or ROOT / "01_dataset_factory/parsed_chunks.txt"
    raw = re.split(r"(?:【)?---\s*Chunk\s+\d+\s*---(?:】)?\s*\n", path.read_text(encoding="utf-8-sig"))
    docs = []
    for index, text in enumerate(part.strip() for part in raw if part.strip()):
        identity = hashlib.sha256(normalized(text).encode()).hexdigest()[:12]
        docs.append({
            "id": f"c{index+1:04d}-{identity}", "text": text, "chunk_index": index,
            "source": "2025研究生手册.pdf", "title": text.splitlines()[0][:80],
            "page": None, "group_id": "",
        })
    return docs


def prepare(seed: int = 20260920) -> dict:
    docs = load_legacy_corpus()
    raw_pairs = read_jsonl(ROOT / "01_dataset_factory/positive_pairs.jsonl")
    by_text: dict[str, list[int]] = defaultdict(list)
    for i, doc in enumerate(docs):
        by_text[normalized(doc["text"])].append(i)
    parent = list(range(len(docs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        parent[find(b)] = find(a)

    for ids in by_text.values():
        for idx in ids[1:]:
            union(ids[0], idx)
    # 原切分存在 50 字重叠。相邻片段有 >=32 字连续重叠时合入同一组。
    for i in range(1, len(docs)):
        left, right = normalized(docs[i-1]["text"]), normalized(docs[i]["text"])
        if SequenceMatcher(None, left[-180:], right[:180], autojunk=False).find_longest_match().size >= 32:
            union(i-1, i)
    pairs: dict[str, dict] = {}
    unmatched = 0
    for row in raw_pairs:
        query = row.get("query", "").strip()
        positions = sorted({i for pos in row.get("pos", []) for i in by_text.get(normalized(pos), [])})
        if not query or not positions:
            unmatched += 1
            continue
        key = normalized(query)
        if key in pairs:
            positions = sorted(set(positions + pairs[key]["positions"]))
        pairs[key] = {"query": query, "positions": positions}
    # 同问不同证据、多正样本均在同一 split，不能只依赖 pos_idx。
    for row in pairs.values():
        for i in row["positions"][1:]:
            union(row["positions"][0], i)
    groups = sorted({find(i) for row in pairs.values() for i in row["positions"]})
    random.Random(seed).shuffle(groups)
    n = len(groups)
    assignment = {g: "train" if i < int(n*.7) else "dev" if i < int(n*.85) else "test" for i, g in enumerate(groups)}
    for i, doc in enumerate(docs):
        doc["group_id"] = f"g{find(i):04d}"
    splits: dict[str, list[dict]] = {s: [] for s in ("train", "dev", "test")}
    for key, row in pairs.items():
        group = find(row["positions"][0])
        splits[assignment[group]].append({
            "id": hashlib.sha256(key.encode()).hexdigest()[:16], "query": row["query"],
            "relevant_ids": [docs[i]["id"] for i in row["positions"]], "group_id": f"g{group:04d}",
        })
    corpus_path = ROOT / "data/processed/corpus.jsonl"
    write_jsonl(corpus_path, docs)
    for split, rows in splits.items():
        write_jsonl(ROOT / f"data/splits/{split}.jsonl", rows)
    group_sets = {s: {r["group_id"] for r in rows} for s, rows in splits.items()}
    query_sets = {s: {normalized(r["query"]) for r in rows} for s, rows in splits.items()}
    assert not any(group_sets[a] & group_sets[b] or query_sets[a] & query_sets[b] for a, b in [("train","dev"),("train","test"),("dev","test")])
    manifest = {
        "seed": seed, "corpus_chunks": len(docs), "raw_questions": len(raw_pairs),
        "unique_questions": len(pairs), "unmatched_questions": unmatched,
        "split_questions": {s: len(r) for s, r in splits.items()},
        "split_groups": {s: len(g) for s, g in group_sets.items()},
        "cross_split_group_overlap": 0, "cross_split_exact_query_overlap": 0,
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "limitations": [
            "原问题是同一手册生成的合成问题，结果不等于真实用户线上效果。",
            "按证据组、相邻连续重叠和规范化重复问题隔离；未保证跨非相邻片段的语义去重。",
            "原仓库微调模型使用过旧题库，不用于此新测试集的无泄漏模型对比。",
            "全量语料可参与检索；只有 train 组标签用于新模型训练。",
            "原始导出缺少页码，引用展示片段编号，不编造页码。"
        ],
    }
    save_json(ROOT / "data/splits/manifest.json", manifest)
    return manifest


def sample_by_group(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """优先覆盖不同证据组，避免抽样被同一片段的同义问题占满。"""
    rng = random.Random(seed)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row)
    groups = list(grouped.values())
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
    output = []
    while groups and len(output) < limit:
        output.extend(g.pop() for g in groups if g)
        groups = [g for g in groups if g]
    return output[:limit]
