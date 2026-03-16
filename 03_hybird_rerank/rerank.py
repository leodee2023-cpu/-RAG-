import os
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
# 🌟 核心修复：顺手把 jieba_preprocess 也导入进来，防止 pickle 找不到回家的路
from hybrid import get_hybrid_retriever, jieba_preprocess

# 🌟 核心修复：把导入的函数强制挂载到当前脚本的全局空间
globals()['jieba_preprocess'] = jieba_preprocess

# --- 配置区 ---
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
RERANKER_MODEL = "C:/Users/32762/.cache/huggingface/hub/models--BAAI--bge-reranker-v2-m3/snapshots/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"

FINAL_TOP_N = 3       

class TransparentReranker:
    """自己手写一个透明的重排器，拒绝 LangChain 吞掉我们的分数！"""
    
    def __init__(self):
        # 1. 获取基础混合检索器
        self.base_retriever = get_hybrid_retriever()
        
        # 2. 显式加载交叉编码器模型
        print(f"⚖️ [重排模块] 正在加载 Reranker 模型: {RERANKER_MODEL}")
        self.cross_encoder = HuggingFaceCrossEncoder(
            model_name=RERANKER_MODEL, 
            model_kwargs={'device': 'cuda'}
        )

    def invoke(self, query: str):
        # 第一步：让基础检索器去海选 (双路召回 + 去重，默认会带回大概 20 个片段)
        retrieved_docs = self.base_retriever.invoke(query)
        
        if not retrieved_docs:
            return []
            
        # 第二步：将问题和候选文档拼接成对子
        # 格式必须是: [[query, doc1], [query, doc2], ...]
        text_pairs = [[query, doc.page_content] for doc in retrieved_docs]
        
        # 第三步：让 RTX 4060 算力全开，对这批对子进行批量打分
        scores = self.cross_encoder.score(text_pairs)
        
        # 第四步：将算出来的分数硬塞进文档的 metadata 里，并按照分数从高到低排序
        for doc, score in zip(retrieved_docs, scores):
            # 将 numpy 的 float32 转为普通的 python float，方便打印
            doc.metadata['rerank_score'] = float(score)
            
        retrieved_docs.sort(key=lambda x: x.metadata['rerank_score'], reverse=True)
        
        # 第五步：截断，只保留最黄金的前 N 个片段
        return retrieved_docs[:FINAL_TOP_N]

if __name__ == "__main__":
    print(">>> 正在启动【透明化重排检索器】测试...")
    final_retriever = TransparentReranker()
    
    print("\n" + "="*50)
    print("🕵️‍♂️ 完整检索系统已上线！")
    print("="*50)
    
    while True:
        query = input("\n🧑‍🎓 请输入测试问题 (输入 q 退出): ")
        if query.lower() in ['q', 'quit']: break
        if not query.strip(): continue
            
        print("\n⏳ 正在执行 [双路召回] -> [交叉打分重排]...")
        
        retrieved_docs = final_retriever.invoke(query)
        
        print(f"\n✅ 最终为您筛选出最黄金的 {len(retrieved_docs)} 个片段：")
        for i, doc in enumerate(retrieved_docs):
            print("-" * 50)
            score = doc.metadata.get('rerank_score', 0.0)
            print(f"🏅 最终排名 [{i+1}] | 🤖 AI相关度打分: {score:.4f}")
            print(f"📄 内容: {doc.page_content[:200]}...")