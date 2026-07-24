import asyncio
import json 
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent 
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import sys

import httpx
from uuid import uuid4
from a2a.client import A2ACardResolver, A2AClient
from a2a.types import MessageSendParams, SendMessageRequest
from langchain.tools import tool


load_dotenv(override=True)


llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)
DB_URI = "postgresql://postgres:postgres@localhost:5433/agent_memory?sslmode=disable"
TRANSLATOR_AGENT_URL = "http://localhost:9999"


@tool
async def delegate_to_translator(text  : str) -> str : 
    """
    Delegate a translation task to the remote Translator Agent.
    USe this whenever the user asksto translate something into English
    """
    async with httpx.AsyncClient() as httpx_client : 
        resolver = A2ACardResolver(httpx_client=httpx_client, base_url=TRANSLATOR_AGENT_URL)
        agent_card = await resolver.get_agent_card()
        client = A2AClient(httpx_client=httpx_client, agent_card=agent_card)
        
        
        payload = {
             "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": text}],
                "messageId": uuid4().hex,
            }
        } 

        request = SendMessageRequest(id=str(uuid4()), params=MessageSendParams(**payload))
        response = await client.send_message(request)     

        result = response.model_dump(mode="json", exclude_none=True)
        return result["result"]["parts"][0]["text"]

async def main() :
    with open("mcp_config.json") as f :
        server_config = json.load(f)
    
    mcp_client = MultiServerMCPClient(server_config)
    tools = await mcp_client.get_tools()
    tools.append(delegate_to_translator)
    
    print("Tools disponibles pour l'orchestrator:", [t.name for t in tools])

    
    async with AsyncPostgresSaver.from_conn_string(DB_URI) as checkpointer : 
        await checkpointer.setup()
        
        
        agent = create_agent(
            model=llm,
            tools=tools,
            checkpointer=checkpointer,
            system_prompt=(
                "You are an orchestrator. Use get_meteo for weather questions, "
                "get_employer for questions about employees, and "
                "delegate_to_translator whenever the user asks for a translation. "
                "Never try to translate text yourself — always delegate it to the tool."
            ),
        )
        
        
        config = {"configurable" : {"thread_id":"1"}}
        
        
        
        test_queries = [
            "Quelle est la météo à Marseille ?",
            "Qui est l'employé Taha et combien gagne-t-il ?",
            "Traduis en anglais : 'le chat est sur la table'",
        ]
        
        
        for query in test_queries:
            print(f"\n=== USER: {query} ===")
            resp = await agent.ainvoke(
                input={"messages": [{"role": "user", "content": query}]},
                config=config,
            )
            for m in resp["messages"]:
                for tc in getattr(m, "tool_calls", None) or []:
                    print(f"  [orchestrator -> tool: {tc['name']}]")
            print("ASSISTANT:", resp["messages"][-1].content)
        
        
        
if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())