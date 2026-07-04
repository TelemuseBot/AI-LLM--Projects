from dotenv import load_dotenv
import os

import streamlit as st
import google.generativeai as genai
from PIL import Image

# Load environment variables
load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


def get_gemini_response(prompt, image):
    model = genai.GenerativeModel("gemini-2.5-flash")

    if prompt.strip():
        response = model.generate_content([prompt, image])
    else:
        response = model.generate_content(image)

    return response.text


# Streamlit Page Configuration
st.set_page_config(
    page_title="Gemini Image Chatbot",
    page_icon="🖼️"
)

st.header("🖼️ Gemini Image Model Application")

# User Prompt
prompt = st.text_input("Enter your prompt")

# Image Upload
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Generate Response"):
        with st.spinner("Generating response..."):
            answer = get_gemini_response(prompt, image)

        st.subheader("Response")
        st.write(answer)