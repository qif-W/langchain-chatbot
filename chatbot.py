from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 加载密钥
load_dotenv()
api_key = os.getenv("ZHIPU_API_KEY")

# 初始化智谱免费模型
llm = ChatOpenAI(
    model="glm-4-flash",
    api_key=api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4/",
    temperature=0.7
)

# 提示词模板
prompt_template = """
你是简洁贴心AI助手，回答简短易懂。
用户提问：{question}
你的回答：
"""
prompt = PromptTemplate(input_variables=["question"], template=prompt_template)

# 新版链式写法（| 管道符，替代旧版 LLMChain）
chat_chain = prompt | llm | StrOutputParser()

# 交互式聊天
def run_chatbot():
    print("=== 智谱免费API LangChain ChatBot 启动 ===")
    print("输入 q 退出对话\n")
    while True:
        user_input = input("你：")
        if user_input.strip().lower() == "q":
            print("AI：再见！")
            break
        # 调用对话链
        res = chat_chain.invoke({"question": user_input})
        print(f"AI：{res}\n")

if __name__ == "__main__":
    run_chatbot()