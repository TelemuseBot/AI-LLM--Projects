import streamlit as st
from langchain_ollama import OllamaLLM

# Initialize our LLM model
ollama = OllamaLLM(model="llama3.2:1b")
st.title("🙂 Llama Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am a chatbot powered by the LLaMA model. How can I assist you today?",
        }
    ]

# Write message history
for message in st.session_state.messages:
    st.chat_message(
        message["role"], avatar="🤖" if message["role"] == "assistant" else "🧑"
    ).write(message["content"])


# Generate response
def generate_response():
    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    prompt = messages[-1]["content"]
    response = ollama.stream(prompt)
    for token in response:
        yield token


if prompt := st.chat_input("Type your message here:"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar="🤖"):
        message_placeholder = st.empty()
        full_response = ""
        for token in generate_response():
            full_response += token
            message_placeholder.markdown(full_response + "▌")
        message_placeholder.markdown(full_response)
    st.session_state.messages.append({"role": "assistant", "content": full_response})
