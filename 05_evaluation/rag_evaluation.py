import os
import sys
import json
import random
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

# 导入 LangChain 相关组件
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 屏蔽底层日志
import warnings
import logging
import jieba
warnings.filterwarnings("ignore")
jieba.setLogLevel(logging.ERROR)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ==========================================
# 🛠️ 防弹路径配置 (强行修复 Windows 斜杠问题)
# ==========================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PROJECT_ROOT = os.path.dirname(CURRENT_DIR).replace("\\", "/")

# 导入你写好的终极混合检索器
sys.path.append(os.path.join(PROJECT_ROOT, '03_hybird_rerank').replace("\\", "/"))
from rerank import TransparentReranker

# ==========================================
# ⚙️ 配置区
# ==========================================
# 1. 测试数据集路径 (已自动指向 01_dataset_factory)
DATASET_PATH = os.path.join(PROJECT_ROOT, "01_dataset_factory", "positive_pairs.jsonl").replace("\\", "/")
# 2. 抽样数量
SAMPLE_SIZE = 30

# 3. 考生模型 (本地 Ollama)
LOCAL_OLLAMA_MODEL = "qwen3:4b" 

# 4. 裁判模型 (Qwen-Max API)
QWEN_API_KEY = os.environ.get("RAG_LLM_API_KEY", "")  # 从环境变量读取，禁止硬编码凭据
QWEN_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
JUDGE_MODEL_NAME = "qwen-max" 

# 5. 裁判专用的微调 Embedding 模型
FINETUNED_EMBED_MODEL = os.path.join(PROJECT_ROOT, "02_embedding_finetune", "bge-finetuned-hust-qa").replace("\\", "/")
# ==========================================

def load_and_sample_data(file_path: str, sample_size: int):
    """读取 JSONL 数据集并随机抽样"""
    print(f"📄 正在加载本地测试题库: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到题库文件: {file_path}")
        
    all_data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                all_data.append(json.loads(line.strip()))
                
    print(f"📚 题库总题数: {len(all_data)}，准备随机抽取 {sample_size} 道题...")
    actual_sample_size = min(sample_size, len(all_data))
    sampled_data = random.sample(all_data, actual_sample_size)
    return sampled_data

def generate_test_dataset(sampled_data):
    """1. 让本地 RAG 引擎完成答题"""
    print("🏃‍♂️ [评测准备] 正在唤醒本地 RAG 引擎准备考试...")
    retriever = TransparentReranker()
    llm = ChatOllama(model=LOCAL_OLLAMA_MODEL, temperature=0.1, base_url="http://localhost:11434")
    
    prompt = PromptTemplate.from_template(
        "基于【参考资料】回答【问题】。如果不包含相关信息，请回答不知道。\n【参考资料】:{context}\n【问题】:{query}\n【回答】:"
    )
    chain = prompt | llm | StrOutputParser()

    data = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    print(f"✍️ [考试开始] RAG 系统正在疯狂作答 {len(sampled_data)} 道题，请耐心等待...")
    
    for idx, item in enumerate(sampled_data):
        # ==========================================
        # 🌟 核心修改：精准适配 positive_pairs 格式
        # ==========================================
        q = item.get("query", "").strip()
        pos_list = item.get("pos", [])
        
        # 将 pos 列表里的黄金片段拼起来，作为给裁判看的“标准答案基准”
        ground_truth = "\n".join(pos_list).strip() if pos_list else ""
                
        if not q or not ground_truth:
            print(f"  ⚠️ 第 {idx+1} 题数据缺失，已跳过。")
            continue
            
        print(f"  [{idx+1}/{len(sampled_data)}] 正在回答: {q[:30]}...")
        
        try:
            # 执行检索
            docs = retriever.invoke(q)
            contexts = [doc.page_content for doc in docs]
            
            # 生成回答
            answer = chain.invoke({"context": "\n".join(contexts), "query": q})
            
            # 记录数据
            data["question"].append(q)
            data["answer"].append(answer)
            data["contexts"].append(contexts)
            data["ground_truth"].append(ground_truth)
        except Exception as e:
            print(f"  ⚠️ 第 {idx+1} 题处理出错，已跳过: {e}")

    print("✅ 答卷收集完毕！\n")
    return Dataset.from_dict(data)

def run_evaluation(dataset):
    """2. 请出 Qwen-Max API 裁判进行高维打分"""
    print(f"⚖️ [裁判入场] 正在连接云端 {JUDGE_MODEL_NAME} 裁判...")
    
    judge_llm = ChatOpenAI(
        api_key=QWEN_API_KEY,
        base_url=QWEN_API_BASE,
        model=JUDGE_MODEL_NAME,
        temperature=0 
    )
    
    print(f"🧠 [裁判之眼] 正在加载你微调的专属 Embedding 模型作为打分基准...")
    if not os.path.exists(FINETUNED_EMBED_MODEL):
        raise FileNotFoundError(f"❌ 致命错误：找不到微调模型路径 {FINETUNED_EMBED_MODEL}")
        
    judge_embeddings = HuggingFaceEmbeddings(
        model_name=FINETUNED_EMBED_MODEL, 
        model_kwargs={'device': 'cuda'}
    )

    print("📊 [开始打分] Qwen-Max 裁判正在逐字核对逻辑并调用 API 计算得分，大概需要几分钟...")
    
    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,      
            answer_relevancy,  
            context_precision, 
            context_recall     
        ],
        llm=judge_llm,
        embeddings=judge_embeddings,
        raise_exceptions=False 
    )

    return result

if __name__ == "__main__":
    try:
        sampled_data = load_and_sample_data(DATASET_PATH, SAMPLE_SIZE)
        eval_dataset = generate_test_dataset(sampled_data)
        results = run_evaluation(eval_dataset)
        
        print("\n" + "="*50)
        print("🏆 RAG 系统最终评测成绩单 🏆")
        print("="*50)
        
        print(results)
        
        df = results.to_pandas()
        csv_path = os.path.join(CURRENT_DIR, "rag_evaluation_results.csv").replace("\\", "/")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        
        print(f"\n✅ 详细题目得分已保存至: {csv_path}")

    except Exception as e:
        print(f"\n❌ 运行发生错误: {str(e)}")
