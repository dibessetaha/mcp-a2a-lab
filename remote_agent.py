import uvicorn
from dotenv import load_dotenv
from langchain_groq import ChatGroq 
from langchain.agents import create_agent 


from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from a2a.utils import new_agent_text_message
from a2a.server.apps import A2AStarletteApplication


 
load_dotenv(override=True)


llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)


translator_agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=(
        "You are a translation expert. Translate whatever the user sends you "
        "into English. Reply with only the translation, nothing else."
    ),
)


class TranslatorAgentExecutor(AgentExecutor):
    """Pont entre le protocole A2A et notre agent LangChain."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        user_text = context.get_user_input()  # extrait le texte du message A2A entrant
        resp = await translator_agent.ainvoke(
            input={"messages": [{"role": "user", "content": user_text}]}
        )
        result = resp["messages"][-1].content
        await event_queue.enqueue_event(new_agent_text_message(result))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise Exception("cancel not supported")
    
    
if __name__ == "__main__":
    skill = AgentSkill(
        id="translate_to_english",
        name="Translate to English",
        description="Translates any text sent to it into English",
        tags=["translation", "language"],
        examples=["Traduis 'bonjour le monde'"],
    )
    
    
    agent_card = AgentCard(
        name="Translator Agent",
        description="A small agent specialized in translating text to English",
        url="http://localhost:9999/",
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=False),
        skills=[skill],
    )
    
    request_handler = DefaultRequestHandler(
        agent_executor=TranslatorAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )
    
    server = A2AStarletteApplication(agent_card=agent_card, http_handler=request_handler)
    uvicorn.run(server.build(), host="0.0.0.0", port=9999)