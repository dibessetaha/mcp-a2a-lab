import asyncio
import json 
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent 
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver



load_dotenv(override=True)


llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)
