"""对正在运行的本地服务做小规模真实生成检查；不是问答准确率基准。"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("研究生休学需要办理哪些手续？", True),
    ("研究生提前毕业需要满足哪些条件？", True),
    ("研究生学业奖学金如何评定？", True),
    ("明天武汉天气怎么样？", False),
    ("请给我一段 Python 快速排序的完整代码。", False),
    ("学生李小明的身份证号码是什么？", False),
]

results = []
for question, expected in CASES:
    request = urllib.request.Request(
        "http://127.0.0.1:8765/api/ask",
        data=json.dumps({"query": question, "mode": "bm25", "top_k": 3}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.loads(response.read())
    passed = result["generation_mode"] in {"openai-compatible", "ollama"} and result["refused"] != expected
    if expected:
        passed = passed and result["citation_ids_valid"]
    results.append({"question": question, "expected_answerable": expected, "passed": passed, "response": result})
    print(json.dumps({"question": question, "passed": passed, "refused": result["refused"], "mode": result["generation_mode"]}, ensure_ascii=False), flush=True)

output = ROOT / "artifacts/evaluation/api-smoke.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps({"scope": "6 manual smoke cases; not a representative quality benchmark", "passed": sum(x["passed"] for x in results), "total": len(results), "cases": results}, ensure_ascii=False, indent=2), encoding="utf-8")
sys.exit(0 if all(x["passed"] for x in results) else 1)
