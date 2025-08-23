# app.py
import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph_database_backend import chatbot, retrieve_all_threads, delete_thread_from_db
import uuid

# ************************ Utility Functions ************************

def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
    """Start a new empty chat (in memory only, no DB write yet)."""
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id

    if 'chat_threads' not in st.session_state:
        st.session_state['chat_threads'] = []
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

    st.session_state['message_history'] = []

def add_thread(thread_id):
    if 'chat_threads' not in st.session_state:
        st.session_state['chat_threads'] = []
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    """Load messages from DB for a given thread."""
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    if not state or not state.values:
        return []
    return state.values.get("messages", [])

def delete_thread(thread_id):
    """Delete a chat thread from memory and MongoDB."""
    # Remove from DB
    deleted = delete_thread_from_db(thread_id)
    print(f"Deleted {deleted} checkpoint docs for thread {thread_id}")

    # Refresh sidebar list
    st.session_state['chat_threads'] = retrieve_all_threads()

    # If deleting active thread → clear state
    if st.session_state.get("thread_id") == thread_id:
        st.session_state['thread_id'] = None
        st.session_state['message_history'] = []

    # Force UI refresh
    st.rerun()


# ************************ Session Setup ************************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = None

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

# ************************ Sidebar UI ************************

st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    col1, col2 = st.sidebar.columns([3, 1])
    with col1:
        if st.button(str(thread_id), key=f"load_{thread_id}"):
            st.session_state['thread_id'] = thread_id
            messages = load_conversation(thread_id)

            temp_messages = []
            for msg in messages:
                role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
                temp_messages.append({'role': role, 'content': msg.content})

            st.session_state['message_history'] = temp_messages

    with col2:
        if st.button("🗑️", key=f"delete_{thread_id}"):
            delete_thread(thread_id)

# ************************ Main Chat UI ************************

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:
    # If no active thread, create a new one now
    if not st.session_state.get("thread_id"):
        reset_chat()

    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            chunk.content for chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            )
        )

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
