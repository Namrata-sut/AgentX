import streamlit as st
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from llm import initialize_llm

# --- 2. RAG PIPELINE: DOCUMENT INGESTION AND VECTOR STORE CREATION ---

def create_vector_store(embeddings):
    """Loads documents, splits them, and creates a FAISS vector store."""
    # Load documents from the specified directory
    # It will look for .pdf files in the 'knowledge_base' folder
    loader = DirectoryLoader('knowledge_base/', glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    if not documents:
        st.warning("No documents found in 'knowledge_base'. The agent will not have any knowledge to draw from.")
        return None

    # Split the documents into smaller, manageable chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(documents)

    # Create the FAISS vector store from the document chunks and embeddings
    # This process converts your text into numerical vectors for similarity search
    vector_store = FAISS.from_documents(texts, embeddings)
    return vector_store


# --- 3. CREATE THE CONVERSATIONAL RAG AGENT ---

def create_conversational_chain(vector_store, llm):
    """Creates a conversational retrieval chain (our RAG agent)."""
    # Set up conversation memory to allow for follow-up questions
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    # ConversationalRetrievalChain is the core of our RAG agent
    # It uses the vector store to retrieve relevant document chunks and passes them to the LLM
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        memory=memory
    )
    return chain


# --- 4. MAIN APPLICATION FLOW ---

def main():
    """Main function to run the Streamlit application."""
    st.set_page_config(page_title="Learning and Development", layout="centered")

    # --- UI Elements inspired by the image ---
    st.image("image.jpg", width=100)
    st.title("Learning And Development")
    st.write("Ask your friendly expert")

    # Initialize components
    llm, embeddings = initialize_llm()

    # Create the vector store (knowledge base) only once
    if 'vector_store' not in st.session_state:
        with st.spinner("Loading and indexing knowledge base... This may take a moment."):
            st.session_state.vector_store = create_vector_store(embeddings)

    # Create the conversational chain (agent)
    if st.session_state.vector_store:
        conversation_chain = create_conversational_chain(st.session_state.vector_store, llm)
    else:
        st.error("Knowledge base could not be created. Please check your documents.")
        st.stop()

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle new user input
    if prompt := st.chat_input("Ask a question about the Platform..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching the knowledge base..."):
                try:
                    # The chain takes the user's question and retrieves relevant info
                    result = conversation_chain({"question": prompt})
                    response = result["answer"]
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_message = f"An error occurred: {e}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})


if __name__ == "__main__":
    main()
