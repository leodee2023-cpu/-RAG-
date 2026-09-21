"""从任意工作目录运行 python -m campus_rag；路径相对项目而非当前目录。"""
import argparse
import json

from .config import Settings


def main():
    parser = argparse.ArgumentParser(description="Campus RAG 实验与服务入口")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="导入原语料并做防泄漏划分")
    sub.add_parser("index", help="构建向量索引")
    sub.add_parser("mine", help="只对训练集挖掘难负样本")
    train = sub.add_parser("train")
    train.add_argument("--steps", type=int, default=80)
    train.add_argument("--batch-size", type=int, default=8)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--split", choices=["dev", "test"], default="test")
    evaluate.add_argument("--limit", type=int, default=100)
    evaluate.add_argument("--skip-rerank", action="store_true")
    ask = sub.add_parser("ask")
    ask.add_argument("query")
    ask.add_argument("--mode", choices=["bm25", "dense", "hybrid", "rerank"], default="rerank")
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    arguments = parser.parse_args()
    settings = Settings.load(arguments.config)
    if arguments.command == "prepare":
        from .data import prepare
        result = prepare(settings.seed)
    elif arguments.command in {"train", "mine"}:
        from .training import train, mine
        result = mine(settings) if arguments.command == "mine" else train(settings, arguments.steps, arguments.batch_size)
        result = {k:v for k,v in result.items() if k not in {"log", "training_query_ids"}}
    elif arguments.command == "evaluate":
        from .evaluation import evaluate
        result = evaluate(settings, arguments.split, arguments.limit, not arguments.skip_rerank)
    elif arguments.command == "serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(settings), host="127.0.0.1", port=arguments.port)
        return
    else:
        from .retrieval import Retriever
        retriever = Retriever(settings)
        if arguments.command == "index":
            retriever.build_index()
            result = {"index_key": retriever.index_key, "chunks": len(retriever.docs), "dimension": retriever.vectors.shape[1]}
        else:
            from .generation import answer
            result = answer(settings, retriever.search(arguments.query, arguments.mode))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
