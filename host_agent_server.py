import asyncio
import json
import sys
from uuid import uuid4

import httpx
import uvicorn
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from a2a.client import A2ACardResolver, A2AClient
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill, MessageSendParams, SendMessageRequest
from a2a.utils import new_agent_text_message


load_dotenv(override=True)

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)
DB_URI = "postgresql://postgres:postgres@localhost:5433/agent_memory?sslmode=disable"
TRANSLATOR_AGENT_URL = "http://localhost:9999"


@tool
async def delegate_to_translator(text : str) -> str:
    """
    Delegate a translation task to the remote Translator Agent.
    Use this whenever the user asks to translate something into English.
    """
    async with httpx.AsyncClient(timeout=10.0) as httpx_client:
        resolver = A2ACardResolver(httpx_client=httpx_client, base_url=TRANSLATOR_AGENT_URL)