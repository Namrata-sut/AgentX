import streamlit as st
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.agents import Tool, initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory

from llm import initialize_llm
from prompt_writting_assistant_prompt import prompt_refinement_template

# --- 2. DEFINE THE AGENT'S SPECIALIZED TOOL ---

def create_prompt_refinement_tool(llm):
    """Creates a tool that analyzes and improves a user's prompt."""
    prompt = PromptTemplate(
        input_variables=["goal", "draft_prompt"],
        template=prompt_refinement_template
    )

    chain = LLMChain(llm=llm, prompt=prompt)

    # The Tool class makes the chain available to the agent
    return Tool(
        name="Prompt Refinement Tool",
        func=chain.run,  # The agent will call the chain's `run` method
        description="Use this tool when a user provides a draft prompt and a goal. This tool will analyze their prompt, teach them relevant prompt engineering techniques, and provide a revised, improved version. You must have both a 'goal' and a 'draft_prompt' to use this tool."
    )


# --- 3. CREATE THE CONVERSATIONAL AGENT ---

def create_assistant_agent(llm, tools):
    """Initializes a conversational agent with memory and its tools."""
    if 'memory' not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(memory_key="chat_history")

    # This prompt gives the agent its overall personality and instructions
    agent_system_prompt = """
    You are a friendly and helpful "Prompt Writing Assistant."
    Your goal is to have a conversation with the user to help them write better prompts.

    - First, understand what the user wants to achieve.
    - If they give you a draft prompt and a goal, use your "Prompt Refinement Tool" to give them a detailed analysis and an improved prompt.
    - If they ask a general question about prompt engineering, answer it directly without using the tool.
    - Be conversational, encouraging, and educational.
    """

    # We use a conversational agent type that can handle chat history and a system message
    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        verbose=True,
        memory=st.session_state.memory,
        agent_kwargs={"system_message": agent_system_prompt},
        handle_parsing_errors=True
    )


# --- 4. MAIN APPLICATION FLOW ---

def main():
    """Main function to run the Streamlit chatbot application."""
    st.set_page_config(page_title="Prompt Writing Assistant", layout="centered")
    st.title("✍️ Prompt Writing Assistant")
    st.write("Need help writing prompts? Talk to me to learn effective prompt techniques!")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    llm = initialize_llm()
    if 'agent' not in st.session_state:
        prompt_tool = create_prompt_refinement_tool(llm)
        st.session_state.agent = create_assistant_agent(llm, [prompt_tool])

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle new user input
    if prompt := st.chat_input("Tell me your goal and your draft prompt..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing and preparing feedback..."):
                try:
                    # The agent decides whether to use the tool or answer directly
                    response = st.session_state.agent.run(input=prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_message = f"An error occurred: {e}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})


if __name__ == "__main__":
    main()
