import asyncio
import sys
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

DB_URI = "postgresql://postgres:postgres@localhost:5433/agent_memory?sslmode=disable"


async def main():
    async with AsyncPostgresSaver.from_conn_string(DB_URI) as checkpointer:
        config = {"configurable": {"thread_id": "1"}}
        checkpoint_tuple = await checkpointer.aget_tuple(config)

        if checkpoint_tuple is None:
            print("Aucun checkpoint pour ce thread_id")
            return

        messages = checkpoint_tuple.checkpoint["channel_values"]["messages"]
        for m in messages:
            print(f"[{m.type}] {m.content}")


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())