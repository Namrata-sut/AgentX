# ==============================================================================
# 1. SETUP AND INITIALIZATION FUNCTIONS
# ==============================================================================
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

def initialize_llm():
    """Initializes and returns the Gemini LLM."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("Google API key is not set. Please set the GOOGLE_API_KEY environment variable.")
        st.stop()
    try:
        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1, google_api_key=api_key)
    except Exception as e:
        st.error(f"Failed to initialize Gemini model: {e}")
        st.stop()

