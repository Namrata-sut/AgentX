import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.agents import Tool, initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory

from llm import initialize_llm


# --- 2. CREATE THE RAG TOOL ---

def create_rag_tool(llm, embeddings):
    """Creates a RAG-based tool for the agent to use."""
    # Load documents from the knowledge base
    try:
        loader = DirectoryLoader('knowledge_base/', glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True)
        documents = loader.load()
        if not documents:
            st.warning("No documents found in 'knowledge_base'. The RAG tool will have no knowledge.")
            return None
    except Exception as e:
        st.error(f"Failed to load documents: {e}")
        return None

    # Split documents and create vector store
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(documents)
    vector_store = FAISS.from_documents(texts, embeddings)

    # Create a conversational retrieval chain. This is the core of the RAG functionality.
    rag_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        return_source_documents=True  # Optionally return source documents
    )

    # Wrap the RAG chain in a Tool class for the agent
    return Tool(
        name="Platform Knowledge Base",
        func=lambda q: rag_chain({"question": q}),  # Use a lambda to match expected input format
        description="Use this tool to answer specific questions about the Platform, its capabilities, and its modules like Audience Explorer, Taxonomy Builder, and Planit. This is your primary source of factual information."
    )


# --- 3. CREATE THE CONVERSATIONAL AGENT ---

def create_expert_agent(llm, tools):
    """Initializes a conversational agent with memory and its tools."""
    if 'memory' not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(memory_key="chat_history")

    system_message = """
    You are a friendly and helpful AI assistant named the "Expert."
    Your primary goal is to answer questions about the Learning and Development platform.

    - When a user asks a specific question about  its features, or processes, you MUST use the "Platform Knowledge Base" tool to find the most accurate and up-to-date information.
    - If the user asks a general conversational question (e.g., "hello", "how are you?"), answer it directly without using the tool.
    - If a question is ambiguous, ask for clarification before using the tool.
    - Always be polite and professional in your responses.
    """

    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        verbose=True,
        memory=st.session_state.memory,
        agent_kwargs={"system_message": system_message},
        handle_parsing_errors=True
    )


# --- 4. MAIN APPLICATION FLOW ---

def main():
    """Main function to run the Streamlit application."""
    st.set_page_config(page_title="Learning Agent", layout="centered")

    # st.image("image.jpg", width=100)
    st.title("Learning And Development")
    st.write("Ask your friendly expert")

    llm, embeddings = initialize_llm()

    # Create the agent with its RAG tool
    if 'agent' not in st.session_state:
        with st.spinner("Initializing Expert and indexing knowledge base..."):
            rag_tool = create_rag_tool(llm, embeddings)
            if rag_tool:
                st.session_state.agent = create_expert_agent(llm, [rag_tool])
                st.info("Expert is ready to answer your questions.")
            else:
                st.error("Agent could not be initialized due to a knowledge base error.")
                st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about the Platform..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # The agent decides whether to use the RAG tool or not
                    response = st.session_state.agent.run(input=prompt)
                    # The RAG chain returns a dict, we need to access the 'answer' key for the agent
                    if isinstance(response, dict) and 'answer' in response:
                        final_answer = response['answer']
                    else:
                        final_answer = response  # For direct conversational answers

                    st.markdown(final_answer)
                    st.session_state.messages.append({"role": "assistant", "content": final_answer})
                except Exception as e:
                    error_message = f"An error occurred: {e}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})


if __name__ == "__main__":
    main()
