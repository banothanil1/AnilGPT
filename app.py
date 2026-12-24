from dotenv import load_dotenv
import os
import certifi

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import json
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    AIMessageChunk,
    ToolMessage
)

from agent import get_agent
from database import (
    init_db,
    save_chat_message,
    get_chat_history,
    create_or_update_conversation,
    list_conversations)

from rag import add_document_to_rag
from tools import set_current_thread_id

app = FastAPI()

templates = Jinja2Templates(directory="templates")

Path('uploads').mkdir(exist_ok=True)
Path('data').mkdir(exist_ok=True)

init_db()

@app.get("/")
async def home(request:Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


if __name__ == "__main__":
    host = os.getenv("APP_HOST","127.0.0.1")
    port = int(os.getenv("APP_PORT","8000"))

    uvicorn.run(
        "app:app",
        host=host,
        port=port,
        reload=True
    )