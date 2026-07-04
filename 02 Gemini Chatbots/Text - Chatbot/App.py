from dotenv import load_dotenv
import streamlit as st
import os
import google.generativeai as genai

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-2.5-flash")
chat = model.start_chat(history=[])


def get_gemini_response(question):
    response = chat.send_message(question)
    return response.text


st.set_page_config(page_title="Chatbot Demo", page_icon="🤖")
st.header("GEMINI LLM APPLICATION")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("Input:", key="input")

submit = st.button("Ask the Question")

if submit and user_input:
    answer = get_gemini_response(user_input)

    st.session_state.chat_history.append(("You", user_input))
    st.session_state.chat_history.append(("Bot", answer))

    st.write(answer)

st.subheader("Chat History")

for role, text in st.session_state.chat_history:
    st.write(f"**{role}:** {text}")