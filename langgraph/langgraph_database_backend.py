import json
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_community.chat_models import ChatOllama
from langgraph.graph.message import add_messages
import atexit
from pymongo import MongoClient

# Use Ollama locally (make sure llama3.2 is pulled with `ollama pull llama3.2`)
llm = ChatOllama(model="llama3.2")

# Define state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Node logic
def chat_node(state: ChatState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}


# MongoDB Config
MONGODB_URI = "mongodb://localhost:27017"
DB_NAME = "chatbot"

# ✅ Proper context-managed checkpointer
checkpointer_ctx = MongoDBSaver.from_conn_string(MONGODB_URI, DB_NAME)
checkpointer = checkpointer_ctx.__enter__()  # manually enter context

# Ensure cleanup on exit
def close_checkpointer():
    checkpointer_ctx.__exit__(None, None, None)

atexit.register(close_checkpointer)


# Build LangGraph
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)


# Utility to retrieve thread IDs
def retrieve_all_threads():
    all_threads = set()
    # ✅ must include "configurable" key to avoid KeyError
    for checkpoint_item in checkpointer.list({"configurable": {}}):
        config = checkpoint_item.config or {}
        thread_id = (
            config.get("configurable", {})
                  .get("thread_id")
        )
        if thread_id:
            all_threads.add(thread_id)
    return list(all_threads)

def delete_thread_from_db(thread_id: str):
    """Delete all checkpoints related to a thread_id directly from MongoDB"""
    client = MongoClient(MONGODB_URI)
    db = client[DB_NAME]
    collection = db["checkpoints"]

    # Try both possible locations of thread_id
    result = collection.delete_many({
        "$or": [
            {"thread_id": thread_id},
            {"metadata.thread_id": f'b"\\"{thread_id}\\""'},  # bytestring encoding
        ]
    })

    print(f"Deleted {result.deleted_count} checkpoint docs for thread {thread_id}")
    return result.deleted_count
