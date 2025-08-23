# rag_app.py
import os
import uuid
import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

# ---------------- Utility ----------------
def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def delete_thread(thread_id):
    if thread_id in st.session_state['chat_threads']:
        st.session_state['chat_threads'].remove(thread_id)
    if st.session_state.get("thread_id") == thread_id:
        reset_chat()

# ---------------- Load RAG ----------------
DATA_DIR = "../data"
retriever = None
if os.path.exists(DATA_DIR):
    st.sidebar.info(f"Using data folder: {DATA_DIR}")
    loader = DirectoryLoader(DATA_DIR, glob="*.txt", loader_cls=TextLoader)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = Chroma.from_documents(splits, embedding=embeddings, persist_directory="./chroma_db")
    retriever = vectorstore.as_retriever()
else:
    st.sidebar.warning("⚠️ Data folder not found, running without RAG")

# ---------------- LLM Setup ----------------
llm = ChatOllama(model="llama3.2", temperature=0)

if retriever:
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
else:
    qa = None

# ---------------- Session Setup ----------------
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = []

add_thread(st.session_state['thread_id'])

# ---------------- Sidebar ----------------
st.sidebar.title("RAG Chatbot")

if st.sidebar.button("➕ New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")

for thread_id in st.session_state['chat_threads'][::-1]:
    col1, col2 = st.sidebar.columns([3, 1])
    with col1:
        if st.button(str(thread_id), key=f"load_{thread_id}"):
            st.session_state['thread_id'] = thread_id
            st.session_state['message_history'] = []
    with col2:
        if st.button("🗑️", key=f"delete_{thread_id}"):
            delete_thread(thread_id)
            st.rerun()

# ---------------- Main Chat UI ----------------
st.title("💬 Bank Policy Chatbot (RAG + Ollama)")

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.write(message['content'])

user_input = st.chat_input("Ask me about bank policy...")

if user_input:
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message("user"):
        st.write(user_input)

    if qa:
        response = qa.run(user_input)
    else:
        response = llm.invoke(user_input).content

    st.session_state['message_history'].append({'role': 'assistant', 'content': response})
    with st.chat_message("assistant"):
        st.write(response)

# ---------------- On Exit: Sentiment + Feedback ----------------
if st.sidebar.button("🚪 Exit Chat"):
    if st.session_state['message_history']:
        conversation_text = "\n".join(
            [f"{msg['role']}: {msg['content']}" for msg in st.session_state['message_history']]
        )
        st.subheader("📊 Conversation Analysis")
        analysis = llm.invoke(f"Analyze the sentiment (positive/negative/neutral) of this conversation:\n{conversation_text}")
        st.write(analysis.content)

    feedback = st.text_area("📝 Please share your feedback before leaving:")
    if st.button("Submit Feedback"):
        st.success("✅ Thank you for your feedback!")
        # Reset after exit
        st.session_state['message_history'] = []
