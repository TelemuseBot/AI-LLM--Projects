import streamlit as st

from langchain_helper import (
    create_vector_db,
    get_qa_chain,
    llm
)

st.set_page_config(
    page_title="Customer Service Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Customer Service Chatbot")

if "db_created" not in st.session_state:
    st.session_state.db_created = False

if st.button("Create Knowledge Base"):

    with st.spinner("Creating Knowledge Base..."):
        create_vector_db()

    st.session_state.db_created = True

    st.success("Knowledge Base Created Successfully!")

question = st.text_input(
    "Ask your question"
)

if question:

    if not st.session_state.db_created:

        st.warning("Please create the Knowledge Base first.")

    else:

        retriever = get_qa_chain()

        docs = retriever.invoke(question)

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
You are a helpful customer support assistant.

Answer ONLY from the context below.

If the answer is not present,
reply exactly:

I don't know.

Context:
{context}

Question:
{question}
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")

        st.write(response.content)

        with st.expander("Retrieved Context"):

            st.write(context)