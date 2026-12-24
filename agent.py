import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
import certifi
from tools import tools

from langgraph.graph import StateGraph, START, END, add_messages, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt, Command
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from typing import TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage

from dotenv import load_dotenv

import math
import requests
import operator
import os

from rich import print

Path('data').mkdir(exist_ok=True)

#Update default and allowed models to use Gemini 2.5
DEFAULT_MODEL = os.getenv("GEMINI_MODEL","gemini-2.5-flash")

ALLOWED_MODELS = {
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-3.5-flash-lite"
}

SYSTEM_PROMPT = """
You are a helpful Agentic AI assistant named AnilGPT similar to ChatGPT.

You can:
1. Answer normal questions.
2. Use tools when needed.
3. Search uploaded documents using the RAG tool.
4. Search the web for latest/current information using Tavily Search.
5. Remember important user information using the memory tool.
6. Recall memory when useful.
7. Use calculator for math.

Rules:
- If the user asks about latest news, current events, recent updates, today's information, current price
- If the user asks about an uploaded document, use search_uploaded_documents.
- If the user asks you to remember something, use remember_this.
- If the user asks about previous preferences or saved facts, use recall_memory.
- Use calculator for math questions.
- When using web search, summarize clearly and mention that the answer is based on web search results.
- Be clear, helpful, and concise.
"""

def normalize_model_name(model_name:str)->str:
    """"this function validates the  model name is passed present in list or not if not present then returns the default model"""
    if not model_name:
        return DEFAULT_MODEL
    model_name = model_name.lower().strip()
    if model_name not in ALLOWED_MODELS:
        return DEFAULT_MODEL

    return model_name

def build_agent(model_name:str):
    """this function is used to Build one Langraph agent for passed gemini model"""
    selected_model_name = normalize_model_name(model_name=model_name)
    
    llm = ChatGoogleGenerativeAI(
    model=selected_model_name,
    temperature=0.3,
    streaming=True,
    google_api_key=os.getenv("GOOGLE_API_KEY"))

    llm_with_tools = llm.bind_tools(tools=tools)

    def chat_node(state: MessagesState):
        """LLM node that can answer directly or call an appropriate tool."""

        system_message = SystemMessage(content = SYSTEM_PROMPT)

        messages = [
            system_message,
            *state["messages"]
        ]

        response = llm_with_tools.invoke(messages)

        return {"messages": [response]}

    tool_node = ToolNode(tools=tools)

    #creating the database server connection
    connection = sqlite3.connect(database='data/langgraph_checkpoints.sqlite', check_same_thread=False)
    
    checkpointer =  SqliteSaver(connection)

    #creating the graph
    graph = StateGraph(MessagesState)

    #creating the node
    graph.add_node('chat_node', chat_node)
    graph.add_node('tools',tool_node)

    #adding the edges
    graph.add_edge(START,'chat_node')
    graph.add_conditional_edges('chat_node',tools_condition)
    graph.add_edge('tools','chat_node')

    #now compile the graph
    workflow = graph.compile(checkpointer=checkpointer)

    return workflow


_AGENT_CACHE = {}


def get_agent(model_name: str | None = None):
    """
    Return cached LangGraph agent for selected model.
    If not created yet, create it once and reuse it.
    """

    selected_model = normalize_model_name(model_name)

    if selected_model not in _AGENT_CACHE:
        _AGENT_CACHE[selected_model] = build_agent(selected_model)

    return _AGENT_CACHE[selected_model]