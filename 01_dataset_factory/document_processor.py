import os
import re
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# --- 配置区 ---
FILE_PATH = "2025研究生手册.pdf" 
OUTPUT_TXT_PATH = "parsed_chunks.txt" 

# 针对 0.6B 模型优化
CHUNK_SIZE = 450
CHUNK_OVERLAP = 50 

# 页眉页脚裁剪高度 (单位: 像素, 通常 A4 纸页眉页脚在上下 50-70 像素内)
TOP_MARGIN = 60
BOTTOM_MARGIN = 60

def extract_text_without_margins(file_path: str):
    """
    使用 pdfplumber 物理裁剪掉每一页的顶部和底部，彻底消除页眉页脚和页码干扰。
    """
    print(f"📄 正在物理裁剪并解析文档: {file_path}")
    full_text = ""
    
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            width = page.width
            height = page.height
            
            # 定义裁剪框 (x0, top, x1, bottom)
            # 这样可以完美避开类似 "华中科技大学研究生院编" 或 "- 1 -" 这样的干扰
            bbox = (0, TOP_MARGIN, width, height - BOTTOM_MARGIN)
            cropped_page = page.within_bbox(bbox)
            
            text = cropped_page.extract_text()
            if text:
                full_text += text + "\n\n"
                
    return full_text

def process_and_split(text: str, chunk_size: int, chunk_overlap: int):
    """
    利用正则前瞻断言，严格按照教务处的层级结构切分，且保证标题不丢失。
    """
    print(f"✂️ 正在按照「规定-章-条-款」层级进行智能切分...")
    
    # 清理多余的连续换行和空格，保持文本紧凑
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        is_separator_regex=True,
        # 🌟 核心魔法：使用正向预查 (?=...)
        # 它会在匹配到这些特征之前切一刀，从而保证“第一章”、“第一条”等字眼完美保留在下一块的开头！
        separators=[
            r"\n(?=.*(?:规定|办法|细则|规范)\s*\n)",   # 1. 最高层级：遇到新的管理规定
            r"\n(?=第[一二三四五六七八九十百]+章\s)",   # 2. 第二层级：章
            r"\n(?=第[一二三四五六七八九十百]+条\s)",   # 3. 第三层级：条
            r"\n(?=[一二三四五六七八九十]+、)",         # 4. 第四层级：中文顿号标号 (一、)
            r"\n(?=（[一二三四五六七八九十]+）)",       # 5. 第五层级：中文括号标号 （一）
            r"\n(?=\d+\.)",                             # 6. 第六层级：阿拉伯数字 (1.)
            r"\n\n",                                    # 7. 段落
            r"。",                                       # 8. 句号
            r"；"                                       # 9. 分号
        ]
    )
    
    # 转换为 LangChain 的 Document 对象再切分
    doc = Document(page_content=text)
    chunks = text_splitter.split_documents([doc])
    
    chunk_texts = [chunk.page_content.strip() for chunk in chunks if len(chunk.page_content.strip()) > 10]
    return chunk_texts

if __name__ == "__main__":
    if not os.path.exists(FILE_PATH):
        print(f"❌ 找不到文件 {FILE_PATH}，请确保它在同级目录下。")
        exit()
        
    try:
        # 1. 物理提取无页眉页脚纯文本
        clean_text = extract_text_without_margins(FILE_PATH)
        
        # 2. 智能层级切分
        processed_chunks = process_and_split(
            text=clean_text,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        
        print(f"🎉 切分完成！文档共被精准切分为 {len(processed_chunks)} 个文本块。")
        
        print(f"💾 正在导出至 {OUTPUT_TXT_PATH}...")
        with open(OUTPUT_TXT_PATH, "w", encoding="utf-8") as f:
            for i, chunk in enumerate(processed_chunks):
                f.write(f"【--- Chunk {i+1} ---】\n")
                f.write(chunk + "\n\n")
                
        print("✅ 第三版测试大功告成！你可以打开 parsed_chunks_v3.txt 享受完美排版的快感了。")
        
    except Exception as e:
        print(f"\n❌ 运行发生错误: {str(e)}")