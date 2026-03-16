import sys
import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- 跨文件夹导入我们的检索器 ---
# 完美适配你当前的文件夹结构
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '03_hybird_rerank')))
from rerank import TransparentReranker

# --- 配置区 ---
# 直接写 ollama list 里看到的名字即可
LLM_MODEL_NAME = "qwen3:4b" 

class RAGEngine:
    def __init__(self):
        print("⚙️ [系统启动] 正在唤醒混合检索器与重排器...")
        self.retriever = TransparentReranker()
        
        print(f"🌐 [大模型] 正在连接本地 Ollama 服务 (模型: {LLM_MODEL_NAME})...")
        # 核心修复：彻底抛弃 transformers，使用 ChatOllama 极速直连！
        self.llm = self._connect_ollama()
        
        print("🔗 [系统启动] 正在组装 LangChain 思考链路...")
        self.rag_chain = self._build_chain()
        print("✅ [系统就绪] 华科教务助手已全面上线！")

    def _connect_ollama(self):
        """通过 langchain_ollama 连接本地后台静默运行的 Ollama 服务"""
        return ChatOllama(
            model=LLM_MODEL_NAME,
            temperature=0.1,                  # 极低温度，防止大模型胡编乱造
            base_url="http://localhost:11434" # Ollama 的默认本地通讯端口
        )

    def _build_chain(self):
        """构建带有强约束 Prompt 的响应链"""
        
        template = """你是一个严谨的大学教务助手。请严格遵守以下规则：
1. 只能基于【参考资料】中提供的信息来回答问题。
2. 如果参考资料中没有提到相关信息，请直接回答：“抱歉，手册中未查找到相关规定。”绝对不要猜测或编造。
3. 回答要简明扼要，条理清晰。


【参考资料】：
{context}

【学生问题】：
{query}

【你的回答】："""
        prompt = PromptTemplate.from_template(template)
        
        def format_docs(docs):
            # 将检索回来的 top 3 黄金片段拼成一段纯文本
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain = (
            {"context": lambda x: format_docs(self.retriever.invoke(x)), "query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return rag_chain

    def chat(self, query: str):
        return self.rag_chain.invoke(query)

if __name__ == "__main__":
    try:
        engine = RAGEngine()
        
        print("\n" + "="*60)
        print("🎓 华科教务助手 (Powered by Ollama Qwen 4B + 本地混合检索)")
        print("="*60)
        
        while True:
            query = input("\n🧑‍🎓 提问 (输入 q 退出): ")
            if query.lower() in ['q', 'quit']: break
            if not query.strip(): continue
            
            print("⏳ 助手正在翻阅手册并思考...")
            
            response = engine.chat(query)
            
            print("\n🤖 助手回答:")
            print("-" * 50)
            print(response.strip())
            print("-" * 50)
            
    except Exception as e:
        print(f"\n❌ 运行发生致命错误: {str(e)}")
        print("💡 提示：请确保你已经安装了 langchain-ollama 库 (pip install langchain-ollama)")
        print("💡 并且 Ollama 服务正在后台运行。")