import streamlit as st
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
from langchain.agents import Tool, initialize_agent, AgentType

from headline_generator_prompt import headline_generator_system_prompt
from src.llm import initialize_llm


# --- 1. SETUP AND INITIALIZATION ---

# def initialize_llm():
#     """Initializes and returns the Gemini LLM."""
#     load_dotenv()
#     api_key = os.getenv("GOOGLE_API_KEY")
#     if not api_key:
#         st.error("Google API key is not set. Please set the GOOGLE_API_KEY environment variable.")
#         st.stop()
#     try:
#         # Agent reasoning works best with highly capable models and low temperature
#         return ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.2, google_api_key=api_key)
#     except Exception as e:
#         st.error(f"Failed to initialize Gemini model: {e}")
#         st.stop()

# --- 2. DEFINE THE AGENT'S TOOL ---

def create_headline_tool(llm, prompt_template):
    """Creates a specialized tool for the agent to use for generating headlines."""
    prompt = PromptTemplate(input_variables=["request"], template=prompt_template)
    chain = LLMChain(llm=llm, prompt=prompt)

    # The 'Tool' class wraps the chain, giving it a name and description for the agent to understand
    return Tool(
        name="Headline Generator",
        func=chain.run,
        description="Use this tool when you need to generate creative headlines for any topic. It takes a user's request as input and returns three headline options with strategic reasoning."
    )

# --- 3. CREATE THE CONVERSATIONAL AGENT ---

def create_agent(llm, tools):
    """Initializes a conversational agent with memory and tools."""
    if 'memory' not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(memory_key="chat_history")

    # `initialize_agent` is the function that builds the agent executor
    # We use a conversational agent type that is designed for chat history
    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        verbose=True, # Set to True to see the agent's thought process
        memory=st.session_state.memory,
        handle_parsing_errors=True # Helps prevent crashes on malformed LLM outputs
    )

# --- 4. MAIN APPLICATION FLOW ---

def main():
    """Main function to run the conversational agent application."""
    st.set_page_config(page_title="Headline Generator Agent", layout="centered")

    # --- UI Elements ---
    # st.image("image.jpg", width=100)
    st.title("Headline Generator Agent")
    st.write("I am an AI agent with a specialized tool for crafting headlines. How can I help you?")

    # --- Example Prompts from the Image ---
    st.subheader("Or try one of these examples:")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Blog post about influencer marketing"):
            user_input = "Generate a headline for a blog post about the rise of influencer marketing."
        if st.button("Case study on brand reinvention"):
            user_input = "Develop a bold headline for a case study on successful brand reinvention."
    with col2:
        if st.button("Pilates campaign for millennials"):
            user_input = "Create a catchy headline for a new digital marketing campaign about Pilates targeting millennials."
        if st.button("Social media strategies in 2025"):
            user_input = "Suggest a compelling headline for an article on the evolution of social media strategies in 2025."

    # Initialize components and chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    llm = initialize_llm()
    if 'agent' not in st.session_state:
        headline_tool = create_headline_tool(llm, prompt_template=headline_generator_system_prompt)
        st.session_state.agent = create_agent(llm, [headline_tool])

    # Display prior chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle new user input
    if prompt := st.chat_input("What headline do you need strategy for?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get the agent's response
        with st.chat_message("assistant"):
            with st.spinner("Agent is thinking and selecting tools..."):
                try:
                    # The agent.run() method executes the full Thought-Action-Observation loop
                    response = st.session_state.agent.run(input=prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_message = f"An error occurred: {e}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})

if __name__ == "__main__":
    main()
