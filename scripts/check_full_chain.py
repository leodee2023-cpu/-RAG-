"""实际调用本地微调 BGE + 混合召回 + 重排 + 生成，不使用假模型。"""
import json
import urllib.request
from pathlib import Path

request=urllib.request.Request('http://127.0.0.1:8765/api/ask',data=json.dumps({'query':'研究生休学需要办理哪些手续？','mode':'rerank','top_k':3}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(request,timeout=180) as response:
    result=json.load(response)
path=Path(__file__).resolve().parents[1]/'artifacts/evaluation/full-chain-smoke.json'
path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'mode':result['mode'],'generation_mode':result['generation_mode'],'refused':result['refused'],'citation_ids_valid':result['citation_ids_valid'],'evidence_count':len(result['evidence']),'timings_ms':result['timings_ms']},ensure_ascii=False))
assert result['generation_mode']=='ollama' and not result['refused'] and result['citation_ids_valid']
