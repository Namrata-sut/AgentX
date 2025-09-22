import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from langchain.agents import create_sql_agent
from langchain.memory import ConversationBufferMemory

from src.llm import initialize_llm

def connect_to_database():
    """Connects to the PostgreSQL database using the connection string."""
    db_uri = os.getenv("POSTGRES_CONNECTION_STRING")
    if not db_uri:
        st.error(
            "PostgreSQL connection string is not set. Please set the POSTGRES_CONNECTION_STRING environment variable.")
        st.stop()
    try:
        return SQLDatabase.from_uri(db_uri)
    except Exception as e:
        st.error(f"Could not connect to the database: {e}")
        st.stop()


# --- 2. CREATE THE SQL AGENT ---

# Make sure you have this import at the top of your file
from langchain_community.agent_toolkits import SQLDatabaseToolkit


def create_audience_sql_agent(llm, db):
    """Initializes a conversational SQL agent with memory."""
    # Setup conversation memory
    if 'memory' not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(memory_key="chat_history")

    toolkit = SQLDatabaseToolkit(db=db, llm=llm)

    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # --- THIS IS THE CORRECTED PART ---
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # create_sql_agent now uses a modern agent type. For Gemini, 'tool-calling' is a great choice.
    return create_sql_agent(
        llm=llm,
        toolkit=toolkit,
        agent_type='tool-calling',  # <-- Change this from AgentType.CONVERSATIONAL_REACT_DESCRIPTION
        verbose=True,
        # For 'tool-calling' agents, memory needs to be passed in agent_executor_kwargs
        agent_executor_kwargs={"memory": st.session_state.memory},
        handle_parsing_errors=True
    )
    # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


# --- 3. MAIN APPLICATION FLOW ---

def main():
    """Main function to run the Streamlit application and manage the chat interface."""
    load_dotenv()
    st.set_page_config(page_title="Audience Explorer Agent", layout="wide")
    st.title("🗣️ Audience Explorer Agent")
    st.write("Ask me questions about your audience data stored in PostgreSQL.")

    # Initialize components
    llm = initialize_llm()
    db = connect_to_database()

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Create the agent only once and store it in the session
    if 'agent' not in st.session_state:
        st.session_state.agent = create_audience_sql_agent(llm, db)
        st.info("Agent initialized. I have connected to the database and can now answer your questions.")

    # Display prior chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle new user input
    if prompt := st.chat_input("e.g., 'How many male online gamers in Australia?'"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your question and querying the database..."):
                try:
                    # The agent will automatically convert the prompt to SQL, run it, and interpret the results
                    response = st.session_state.agent.run(input=prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_message = f"An error occurred: {e}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})


if __name__ == "__main__":
    main()
