from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import Ollama
import streamlit as st

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert in data science and a helpful assistant. Your task is to provide clear, concise and easy to understand responses to the user's questions. You should provide step-by-step explanations and examples whenever possible. If you are unsure about an answer, please indicate that you are not certain and provide any relevant information that may help the user find the answer."
        ),
        ("user", "Question : {question}"),
    ]
)

st.title("LLM basic using Ollama")
input_text = st.text_input("Enter your question here:")

llm = Ollama(model="llama3.2:1b")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

if input_text:
    st.write(chain.invoke({"question": input_text}))