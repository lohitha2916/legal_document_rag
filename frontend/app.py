import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/ask"

st.title("⚖️ Legal RAG Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Ask your question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    try:
        response = requests.post(API_URL, json={"question": user_input})

        if response.status_code == 200:
            data = response.json()
            answer = data.get("answer", data.get("error", "Unknown error"))
        else:
            answer = "❌ Backend error"

    except:
        answer = "❌ Cannot connect to backend"

    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.write(answer)