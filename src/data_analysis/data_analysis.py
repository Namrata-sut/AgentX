import os
import pandas as pd
import streamlit as st
from typing import Dict, Any
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain.memory import ConversationBufferMemory
from src.llm import initialize_llm
from data_analysis_prompt import data_analysis_prompt, AGENT_WITH_MEMORY_PROMPT

# ==============================================================================
# 2. DATA PROCESSING
# ==============================================================================

def read_file_to_df(uploaded_file) -> pd.DataFrame:
    """Reads an uploaded CSV or Excel file into a pandas DataFrame."""
    try:
        uploaded_file.seek(0)
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        if file_extension == ".csv":
            return pd.read_csv(uploaded_file)
        else:
            return pd.read_excel(uploaded_file, engine='openpyxl')
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return None

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Performs automated cleaning on key columns (e.g., 'Spend')."""
    df_clean = df.copy()
    spend_column_name = 'Spend'
    if spend_column_name in df_clean.columns and not pd.api.types.is_numeric_dtype(df_clean[spend_column_name]):
        try:
            df_clean[spend_column_name] = df_clean[spend_column_name].replace({r'\$': '', r',': ''}, regex=True).astype(float)
        except Exception:
            # Fails silently if cleaning doesn't work, agent will have to handle it
            pass
    return df_clean

def get_programmatic_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Generates a structured summary of the DataFrame."""

    def column_summary(series: pd.Series) -> Dict[str, Any]:
        res = {'dtype': str(series.dtype), 'missing': f"{series.isna().sum()} ({series.isna().mean():.2%})",
               'unique_values': series.nunique() if series.nunique() is not None else "N/A"}
        if pd.api.types.is_numeric_dtype(series):
            desc = series.describe()
            res.update(
                {'min': desc.get('min'), 'max': desc.get('max'), 'mean': desc.get('mean'), 'median': series.median()})
        else:
            res['top_values'] = series.value_counts().head(3).to_dict()
        return res

    overview = {'rows': df.shape[0], 'columns': df.shape[1], 'column_details': {}}
    max_columns = 30
    cols_to_process = df.columns[:max_columns]
    for col in cols_to_process:
        overview['column_details'][str(col)] = column_summary(df[col])
    if len(df.columns) > max_columns:
        overview['truncated_info'] = f"Analysis limited to the first {max_columns} columns."
    return overview


def get_llm_explanation(summary: Dict[str, Any], llm, template) -> str:
    """Generates a natural language explanation of the data summary."""
    prompt = PromptTemplate(template=template, input_variables=["summary"])
    chain = LLMChain(llm=llm, prompt=prompt)
    return chain.run(summary=str(summary))

# ==============================================================================
# 3. AGENT AND CONVERSATION LOGIC
# ==============================================================================

def create_conversational_agent(df: pd.DataFrame, llm):
    """Creates a conversational pandas agent with memory and a custom prompt."""
    if 'memory' not in st.session_state:
        # Setup the memory buffer
        st.session_state.memory = ConversationBufferMemory(
            memory_key="chat_history",
            input_key="input" # Important: matches the 'input' variable in the prompt
        )

    # create_pandas_dataframe_agent is the main function to build the agent
    agent = create_pandas_dataframe_agent(
        llm=llm,
        df=df,
        verbose=True,
        allow_dangerous_code=True,
        # Pass agent_executor_kwargs to configure the agent's runtime behavior
        agent_executor_kwargs={
            "memory": st.session_state.memory,
            # This provides a robust fallback for when the LLM's output is not formatted correctly
            "handle_parsing_errors": "Check your output and make sure it conforms to the expected format. If you cannot parse the output, try to reformat it."
        },
        # Inject our custom prompt that includes the 'chat_history' placeholder
        prompt=PromptTemplate(
            input_variables=['df_head', 'chat_history', 'input', 'agent_scratchpad'],
            template=AGENT_WITH_MEMORY_PROMPT
        )
    )
    return agent

# ==============================================================================
# 4. MAIN APPLICATION FLOW
# ==============================================================================

def main():
    """Main function to run the Streamlit application and manage the chat interface."""
    st.set_page_config(page_title="Conversational Data Agent", layout="wide")
    st.title("Conversational Data Analysis Agent")

    # Initialize chat history in Streamlit's session state if it doesn't exist
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Initialize components
    llm = initialize_llm()
    uploaded_file = st.file_uploader("Upload your Excel or CSV file to start the chat", type=["xlsx", "xls", "csv"])

    if uploaded_file:
        df_original = read_file_to_df(uploaded_file)
        if df_original is not None:
            # Step 1: Clean Data
            df_clean = clean_data(df_original)

            # Step 2: Automated Analysis
            st.header("Step 2: Automated Initial Analysis")
            st.subheader("Data Preview (First 100 Rows of Cleaned Data)")
            st.dataframe(df_clean.head(100))

            with st.spinner("Running automated analysis..."):
                summary = get_programmatic_summary(df_clean)
                explanation = get_llm_explanation(summary, llm, data_analysis_prompt)

            st.subheader("Programmatic Summary")
            st.json(summary)
            st.subheader("AI-Generated Overview")
            st.markdown(explanation)

            # Step 3: Interactive Agent Q&A
            if 'agent' not in st.session_state:
                st.session_state.agent = create_conversational_agent(df_clean, llm)

            st.success("Data loaded successfully. The agent is ready. Ask your first question below.")

            # Display the conversation history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            # Capture new user input from the chat interface
            if prompt := st.chat_input("Ask a question about your data... (e.g., 'What is the total spend?')"):
                # Add user's message to the UI and history
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                # Get the agent's response
                with st.chat_message("assistant"):
                    with st.spinner("Agent is thinking..."):
                        try:
                            # The agent.run() method executes the full reasoning loop
                            response = st.session_state.agent.run(input=prompt)
                            st.markdown(response)
                            # Add the agent's successful response to history
                            st.session_state.messages.append({"role": "assistant", "content": response})
                        except Exception as e:
                            error_message = f"The agent encountered an error: {e}"
                            st.error(error_message)
                            # Add the error message to history so the user sees it
                            st.session_state.messages.append({"role": "assistant", "content": error_message})
    else:
        st.info("Please upload a file to activate the agent.")

if __name__ == "__main__":
    main()
