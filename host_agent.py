import asyncio
import json 
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent 
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import sys


load_dotenv(override=True)


llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)
DB_URI = "postgresql://postgres:postgres@localhost:5433/agent_memory?sslmode=disable"


async def main() :
    with open("mcp_config.json") as f :
        server_config = json.load(f)
    
    mcp_client = MultiServerMCPClient(server_config)
    tools = await mcp_client.get_tools()
    
    
    async with AsyncPostgresSaver.from_conn_string(DB_URI) as checkpointer : 
        await checkpointer.setup()
        
        
        agent = create_agent(
            model = llm, 
            tools=tools,
            checkpointer=checkpointer,
            system_prompt="Answer the user's question using the provded tools"
        )
        
        
        config = {"configurable" : {"thread_id":"1"}}
        resp = await agent.ainvoke(
            input={"messages" : [{"role" : "user" , "content" : "C quoi mon prenom ?"}]},
            config=config,
        )
        
        print(resp["messages"][-1].content)
        
        
if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())