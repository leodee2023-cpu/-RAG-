import os
import re
import jieba
import pickle # 用于序列化保存 BM25 模型
from langchain_community.vectorstores import FAISS
# 🌟 修复了旧版弃用警告，使用最新的官方包
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document

# --- 配置区 ---
CORPUS_PATH = "../01_dataset_factory/parsed_chunks.txt" 
FINETUNED_EMBED_MODEL = "../02_embedding_finetune/bge-finetuned-hust-qa"

# 🌟 新增：数据库本地保存路径
FAISS_INDEX_PATH = "./faiss_local_index"
BM25_INDEX_PATH = "./bm25_local_index.pkl"

VECTOR_TOP_K = 10     
BM25_TOP_K = 10       

def load_corpus(file_path: str):
    """读取语料库"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到 {file_path}")
        
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    raw_chunks = re.split(r'【--- Chunk \d+ ---】\n', content)
    
    if len(raw_chunks) <= 1:
         raw_chunks = re.split(r'--- Chunk \d+ ---\n', content)
         
    docs = [Document(page_content=chunk.strip()) for chunk in raw_chunks if chunk.strip()]
    return docs

def jieba_preprocess(text: str):
    """BM25 专用的分词函数"""
    return jieba.lcut(text)

def get_hybrid_retriever():
    """获取混合检索器（带本地持久化缓存机制）"""
    
    # 1. 初始化 Embedding 模型 (无论是构建还是读取，都需要它)
    print(f"🧠 [检索模块] 正在加载 Embedding 模型...")
    embeddings = HuggingFaceEmbeddings(
        model_name=FINETUNED_EMBED_MODEL,
        model_kwargs={'device': 'cuda'}
    )
    
    # ==========================================
    # 🌟 核心升级：向量数据库的保存与读取逻辑
    # ==========================================
    if os.path.exists(FAISS_INDEX_PATH):
        print(f"💾 [检索模块] 发现本地 FAISS 缓存，正在从 {FAISS_INDEX_PATH} 极速加载...")
        # allow_dangerous_deserialization 是 LangChain 安全机制要求，本地受信任文件可开启
        vectorstore = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        print("🧮 [检索模块] 未发现本地向量库，正在重新计算并构建 FAISS 索引...")
        docs = load_corpus(CORPUS_PATH)
        vectorstore = FAISS.from_documents(docs, embeddings)
        vectorstore.save_local(FAISS_INDEX_PATH)
        print(f"✅ [检索模块] FAISS 索引已持久化保存至 {FAISS_INDEX_PATH}")
        
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": VECTOR_TOP_K})

    # ==========================================
    # 🌟 核心升级：BM25 关键词库的保存与读取逻辑
    # ==========================================
    if os.path.exists(BM25_INDEX_PATH):
        print(f"💾 [检索模块] 发现本地 BM25 缓存，正在从 {BM25_INDEX_PATH} 极速加载...")
        with open(BM25_INDEX_PATH, 'rb') as f:
            bm25_retriever = pickle.load(f)
    else:
        print("🔤 [检索模块] 未发现本地关键词库，正在进行分词并构建 BM25 索引...")
        # 只有在没有缓存时，才需要加载原始语料
        if 'docs' not in locals():
            docs = load_corpus(CORPUS_PATH)
        bm25_retriever = BM25Retriever.from_documents(docs, preprocess_func=jieba_preprocess)
        bm25_retriever.k = BM25_TOP_K
        with open(BM25_INDEX_PATH, 'wb') as f:
            pickle.dump(bm25_retriever, f)
        print(f"✅ [检索模块] BM25 索引已持久化保存至 {BM25_INDEX_PATH}")

    # 3. 混合与去重
    print("🤝 [检索模块] 融合完毕 (权重: 向量 0.7, 关键词 0.3)")
    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.7, 0.3] 
    )
    
    return ensemble_retriever

if __name__ == "__main__":
    print(">>> 正在启动【混合检索器】独立测试...")
    retriever = get_hybrid_retriever()
    
    while True:
        query = input("\n🧑‍🎓 提问 (输入 q 退出): ")
        if query.lower() in ['q', 'quit']: break
        
        results = retriever.invoke(query)
        print(f"\n✅ 混合召回并去重后，共得到 {len(results)} 个片段 (未重排)：")
        for i, doc in enumerate(results[:5]): 
            print("-" * 40)
            print(f"📄 召回 [{i+1}]: {doc.page_content[:100]}...")