import os
import json
import re
import time
from tqdm import tqdm
from langchain_openai import ChatOpenAI

# --- 配置区 ---
DASHSCOPE_API_KEY = os.environ.get("RAG_LLM_API_KEY", "")  # 从环境变量读取，禁止硬编码凭据
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen3-max" 

INPUT_TXT_PATH = "parsed_chunks.txt"   # 上一步生成的切分文件
OUTPUT_JSONL_PATH = "positive_pairs.jsonl" # 这一步输出的正样本数据集

QUESTIONS_PER_CHUNK = 3

def load_chunks_from_txt(file_path: str):
    """
    读取第一步生成的 txt 文件，并将每个 Chunk 还原成列表元素。
    """
    print(f"📄 正在读取分块文件: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到 {file_path}，请先运行第一步的切分脚本。")
        
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # 利用我们在上一步设置的【--- Chunk X ---】分隔符来还原数据
    raw_chunks = re.split(r'【--- Chunk \d+ ---】\n', content)
    
    # 过滤掉空字符串，并去除首尾多余换行
    chunks = [chunk.strip() for chunk in raw_chunks if chunk.strip()]
    print(f"✅ 成功加载 {len(chunks)} 个文本块，准备开始生成问答对。")
    return chunks

def generate_positive_qa(chunks: list):
    """
    调用 Qwen-Max 针对每个文本块生成真实的学生提问。
    """
    llm = ChatOpenAI(
        api_key=DASHSCOPE_API_KEY,
        base_url=BASE_URL,
        model=MODEL_NAME,
        temperature=0.7,
        max_retries=3 # 增加重试次数，防止网络波动
    )
    
    # 使用极简指令：直接输出字符串数组，杜绝 JSON 解析报错
    system_prompt = (
        "你是一个专业的大学教务系统数据标注专家。\n"
        "任务：根据提供的文本（Context），模拟学生口吻生成 3 个真实、自然的问题。\n"
        "要求：\n"
        "1. 问题必须能从Context中找到明确、唯一的答案。\n"
        "2. 必须且只能输出一个严格的 JSON 字符串数组，不要包含任何其他文字。\n"
        "示例：[\"挂科了怎么申请补考？\", \"第二专业的学分怎么计算？\"]"
    )

    dataset = []
    print(f"\n🤖 正在调用 {MODEL_NAME} 批量生成正样本...")
    
    # 注意：这里默认处理所有分块。如果想先小批量测试，可以把 chunks 改为 chunks[:20]
    for i, text in enumerate(tqdm(chunks)):
        try:
            prompt = f"Context: {text}\n请输出 JSON 数组："
            response = llm.invoke([
                ("system", system_prompt),
                ("user", prompt)
            ])
            
            raw_content = response.content
            
            # 使用我们测试过最稳健的正则提取逻辑
            match = re.search(r'\[.*\]', raw_content, re.DOTALL)
            if not match:
                print(f"\n⚠️ 分块 {i} 提取 JSON 数组失败，已跳过。")
                continue
                
            json_str = match.group()
            questions = json.loads(json_str)
            
            # 格式校验与数据组装
            if isinstance(questions, list):
                for q in questions:
                    if isinstance(q, str) and len(q.strip()) > 2:
                        dataset.append({
                            "query": q.strip(),    # 提问 (Qwen 生成)
                            "pos": [text],         # 正样本原文 (你的切分块)
                            "pos_idx": i           # 记录原始索引，用于下一步过滤硬负样本
                        })
            
            time.sleep(0.5) # 控制并发频率，避免触发阿里云 API 限流
            
        except Exception as e:
            print(f"\n⚠️ 分块 {i} 发生意外错误，已跳过: {str(e)}")
            continue
            
    return dataset

if __name__ == "__main__":
    try:
        # 1. 加载切分好的文本
        all_chunks = load_chunks_from_txt(INPUT_TXT_PATH)
        
        # 2. 调用大模型生成 QA 对
        positive_dataset = generate_positive_qa(all_chunks)
        
        if not positive_dataset:
            print("\n❌ 生成失败，数据集为空，请检查网络或 API Key 余额。")
            exit()
            
        # 3. 将正样本保存为 JSONL 格式
        print(f"\n💾 正在保存正样本数据集至 {OUTPUT_JSONL_PATH}...")
        with open(OUTPUT_JSONL_PATH, "w", encoding="utf-8") as f:
            for entry in positive_dataset:
                # ensure_ascii=False 保证中文正常显示而不是 Unicode 编码
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                
        print(f"🎉 任务完成！共成功合成 {len(positive_dataset)} 条正样本数据。")
        print("💡 下一步，我们将使用本地 Embedding 模型为这些问题挖掘『硬负样本』。")
        
    except Exception as e:
        print(f"\n❌ 运行发生致命错误: {str(e)}")
