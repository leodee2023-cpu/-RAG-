import os
import json
import numpy as np
import faiss
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# --- 配置区 ---
INPUT_TXT_PATH = "parsed_chunks.txt"       # 第一步的纯文本切分库 (语料库)
INPUT_JSONL_PATH = "positive_pairs.jsonl"     # 第二步生成的正样本数据集
OUTPUT_JSONL_PATH = "fine_tune_data.jsonl"    # 最终输出的完整微调数据集 (含正负样本)

# 使用轻量级模型来挖掘负样本，速度快且效果足够好
LOCAL_EMBED_MODEL = "BAAI/bge-small-zh-v1.5"  

def load_chunks_from_txt(file_path: str):
    """读取切分好的语料库"""
    print(f"📄 正在加载全局语料库: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到 {file_path}")
        
    import re
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    raw_chunks = re.split(r'【--- Chunk \d+ ---】\n', content)
    chunks = [chunk.strip() for chunk in raw_chunks if chunk.strip()]
    return chunks

def load_positive_pairs(file_path: str):
    """读取上一步生成的正样本数据集"""
    print(f"📄 正在加载正样本数据: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到 {file_path}")
        
    dataset = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                dataset.append(json.loads(line.strip()))
    return dataset

def mine_and_save_negatives(corpus_chunks: list, dataset: list, output_path: str):
    """利用本地 Embedding 模型为每个问题检索硬负样本，并实时保存"""
    print(f"\n🧠 正在加载本地检索模型 {LOCAL_EMBED_MODEL} 到 GPU...")
    # 自动调用 RTX 4060 的 CUDA 进行加速
    embed_model = SentenceTransformer(LOCAL_EMBED_MODEL, device='cuda')
    
    print("🧮 正在为全局语料库计算向量特征 (构建索引库)...")
    # 计算全库向量，并强制转换为 float32 以防 FAISS 报错
    corpus_embeddings = embed_model.encode(corpus_chunks, convert_to_tensor=True, show_progress_bar=True)
    corpus_embeddings = corpus_embeddings.cpu().numpy().astype(np.float32)

    # 初始化 FAISS L2 距离索引
    d = corpus_embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(corpus_embeddings)

    print(f"\n⛏️ 开始挖掘硬负样本并实时写入: {output_path}")
    total_processed = 0
    
    with open(output_path, "w", encoding="utf-8") as f:
        for item in tqdm(dataset, desc="负样本检索进度"):
            # 1. 对当前问题进行向量化
            query_emb = embed_model.encode([item['query']]).astype(np.float32)
            
            # 2. 在全库中检索最相似的 Top 5 文本块
            D, I = index.search(query_emb, k=5)
            
            # 3. 过滤逻辑：剔除掉正样本所在的 Chunk
            hard_neg = ""
            for idx in I[0]:
                if idx != item.get('pos_idx', -1):
                    hard_neg = corpus_chunks[idx]
                    break  # 找到第一个非正样本的高相似度片段，直接采用
            
            # 4. 组装最终的三元组数据格式
            item['neg'] = [hard_neg] if hard_neg else []
            
            # 5. 清理临时索引字段，保持最终数据干净
            if 'pos_idx' in item:
                del item['pos_idx']
                
            # 6. 实时落盘
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
            
            total_processed += 1
            
    return total_processed

if __name__ == "__main__":
    try:
        all_chunks = load_chunks_from_txt(INPUT_TXT_PATH)
        positive_data = load_positive_pairs(INPUT_JSONL_PATH)
        
        print(f"✅ 成功加载 {len(all_chunks)} 个语料块，{len(positive_data)} 条正样本提问。")
        
        total_count = mine_and_save_negatives(all_chunks, positive_data, OUTPUT_JSONL_PATH)
        
        print(f"\n🎉 第一大阶段完美收官！")
        print(f"✅ 共成功构建 {total_count} 条完整的微调数据，已保存至: {OUTPUT_JSONL_PATH}")
        print("💡 接下来，我们就可以拿着这份黄金数据集，去微调你的 Embedding 模型了！")
        
    except Exception as e:
        print(f"\n❌ 运行发生致命错误: {str(e)}")