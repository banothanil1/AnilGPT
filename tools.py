import os
import sqlite3
from pathlib import Path
from rag import retrieve_from_rag
from dotenv import load_dotenv
import certifi
from database import save_memory,search_memory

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

load_dotenv()

CURRENT_THREAD_ID = "default"

def set_current_thread_id(thread_id:str):
    global CURRENT_THREAD_ID
    CURRENT_THREAD_ID = thread_id

#tools
search_tool = TavilySearch(
    max_results = 5,
    topic = "general",
    search_depth = "advanced"
)

@tool
def remember_this(memory:str):
    """save an important user preferences or fact into long-term-memory. use this when user asks you to rember something.
    """
    return save_memory(
        thread_id=CURRENT_THREAD_ID,
        memory=memory
    )

@tool
def recall_memory(query:str):
    """Recall Saved long-term memories about user or this conversation"""
    return search_memory(
        thread_id=CURRENT_THREAD_ID,
        query=query
    )

@tool
def search_uploaded_documents(query: str) -> str:
    """
    Search uploaded documents for relevant information.
    Use this when the user asks about uploaded PDFs, DOCX, TXT, notes, files, or documents.
    """

    return retrieve_from_rag(
        query=query,
        thread_id=CURRENT_THREAD_ID
    )
@tool
def calculator(expression: str) -> str:
    """
    Perform mathematical calculations.
    Supports addition, subtraction, multiplication, division,
    power, square root and other basic mathematical operations.

    Example: 25 * 4 + 100
    """

    try:
        allowed_names = {
            "sqrt": math.sqrt,
            "pow": math.pow,
            "ceil": math.ceil,
            "floor": math.floor,
            "abs": abs,
            "round": round,
            "pi": math.pi,
            "e": math.e
        }

        result = eval(
            expression,
            {"__builtins__": {}},
            allowed_names
        )

        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"

#purchase stock
@tool
def purchase_stock(symbol: str, quantity: int, price: float):
    """
    Purchase stocks after getting human approval.

    Args:
        symbol:symbol of the stock.
        quantity: Number of shares to purchase.
        price: Price per share.
    """

    total_amount = quantity * price

    # Prepare purchase details for human approval
    purchase_details = {
        "symbol": symbol,
        "quantity": quantity,
        "price_per_share": price,
        "total_amount": total_amount
    }

    # Pause execution and request human approval
    human_review = interrupt({
        "message": "Approval required for stock purchase!",
        "purchase_details": purchase_details
    })

    # Check human decision
    if human_review.lower() == "approved":

        # Dummy purchase execution
        return {
            "status": "SUCCESS",
            "message": f"Successfully purchased {quantity} shares of {symbol}.",
            "total_amount": total_amount
        }

    else:
        return {
            "status": "CANCELLED",
            "message": f"Purchase of {symbol} was rejected by human."
        }
#get stock price tool
@tool
def get_stock_price(symbol:str)->dict:
    """fetch latest stock price for a given symbol (e.g. 'AAPL'.'TSLA')
    using alpha vantage with api key in the url.
    """
    STOCK_PRICE_API_KEY = os.getenv("STOCK_PRICE_API_KEY")
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={STOCK_PRICE_API_KEY}"
    
    response = requests.get(url, timeout=15)

    response.raise_for_status()

    return response.json()

#get whether tool
@tool
def get_current_weather(city: str) -> dict:
    """
    Get the current weather information for a given city.
    Input should be a city name, for example Hyderabad or Mumbai.
    """

    api_key = os.getenv("WEATHER_API_KEY")

    if not api_key:
        return {"error": "Weather API key is missing"}

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }

    try:
        response = requests.get(url, params=params, timeout=10)

        if response.status_code != 200:
            return {
                "error": response.json(),
                "status_code": response.status_code
            }

        data = response.json()

        return {
            "city": data["name"],
            "temperature": data["main"]["temp"],
            "feels_like": data["main"]["feels_like"],
            "humidity": data["main"]["humidity"],
            "weather": data["weather"][0]["description"],
            "wind_speed": data["wind"]["speed"]
        }

    except requests.exceptions.RequestException as e:
        return {"error": str(e)}

#calculator tool
@tool
def calculator(expression: str) -> str:
    """
    Perform mathematical calculations.
    Supports addition, subtraction, multiplication, division,
    power, square root and other basic mathematical operations.

    Example: 25 * 4 + 100
    """

    try:
        allowed_names = {
            "sqrt": math.sqrt,
            "pow": math.pow,
            "ceil": math.ceil,
            "floor": math.floor,
            "abs": abs,
            "round": round,
            "pi": math.pi,
            "e": math.e
        }

        result = eval(
            expression,
            {"__builtins__": {}},
            allowed_names
        )

        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"


tools = [calculator,search_uploaded_documents,recall_memory,remember_this,search_tool,get_current_weather,get_stock_price,purchase_stock]