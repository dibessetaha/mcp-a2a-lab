from dotenv import load_dotenv 
from langchain_groq import ChatGroq

load_dotenv(override=True)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)
print(llm.invoke("Say hello in one sentence").content)