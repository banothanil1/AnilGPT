import os
from dotenv import load_dotenv
from agent import get_agent
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from database import init_db

init_db()
load_dotenv()

agent = get_agent("gemini-3.5-flash-lite")

config = {
    "configurable" : {
        "thread_id" : "default"
    }
}

for message,chunk in agent.stream(
    {"messages": [HumanMessage(content = "what is my name ?")]},
    config = config,
    stream_mode = 'messages'):

    if message.content:
        if isinstance(message.content, str):
            print(message.content, end="", flush=True)

        elif isinstance(message.content, list):
            for block in message.content:
                if block.get("type") == "text":
                    print(block.get("text", ""), end="", flush=True)