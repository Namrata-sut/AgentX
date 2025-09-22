# ==============================================================================
# 1. SETUP AND INITIALIZATION FUNCTIONS
# ==============================================================================
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# # --- 1. SETUP AND INITIALIZATION ---
#
def initialize_llm():
    """Initializes and returns the Gemini LLM and Embeddings model."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("Google API key is not set. Please set the GOOGLE_API_KEY environment variable.")
        st.stop()
    try:
        llm= ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1, google_api_key=api_key)
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
        return llm, embeddings
    except Exception as e:
        st.error(f"Failed to initialize Google AI models: {e}")
        st.stop()