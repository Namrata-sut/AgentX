import os
import pandas as pd
import streamlit as st
from typing import Dict, Any
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from llm import initialize_llm
from data_analysis_prompt import data_analysis_prompt

# ==============================================================================
# 2. DATA PROCESSING AND SUMMARY FUNCTIONS
# ==============================================================================

def read_file_to_df(uploaded_file) -> pd.DataFrame:
    """Reads an uploaded file into a pandas DataFrame."""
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
    """Performs automated data cleaning on a copy of the DataFrame."""
    df_clean = df.copy()
    with st.expander("Show Cleaning Details"):
        # You can add more cleaning rules here for other columns
        spend_column_name = 'Spend'
        if spend_column_name in df_clean.columns:
            if not pd.api.types.is_numeric_dtype(df_clean[spend_column_name]):
                st.write(f"Attempting to clean column: '{spend_column_name}'")
                try:
                    df_clean[spend_column_name] = df_clean[spend_column_name].replace({r'\$': '', r',': ''},
                                                                                      regex=True).astype(float)
                    st.success(f"'{spend_column_name}' column successfully converted to numeric.")
                except Exception as e:
                    st.warning(f"Could not clean '{spend_column_name}': {e}")
            else:
                st.info(f"'{spend_column_name}' column is already numeric.")
        else:
            st.info(f"No column named '{spend_column_name}' found to clean.")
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
# 3. AGENT INTERACTION FUNCTION
# ==============================================================================

def initialize_and_run_agent(df: pd.DataFrame, llm):
    """Initializes the pandas agent and handles user Q&A."""
    st.header("Step 3: Ask Follow-up Questions")
    st.write("The initial analysis is complete. You can now ask specific questions about your data.")

    try:
        agent = create_pandas_dataframe_agent(
            llm=llm,
            df=df,
            verbose=True,
            handle_parsing_errors="Check your output and make sure it conforms to the expected format. If you cannot parse the output, try to reformat it.",
            allow_dangerous_code=True
        )
    except Exception as e:
        st.error(f"Failed to initialize the agent: {e}")
        st.stop()

    user_question = st.text_input(
        "Ask the agent a question:",
        placeholder="e.g., 'What is the total spend?' or 'Which campaign had the highest cost?'"
    )

    if user_question:
        with st.spinner("The agent is analyzing your question..."):
            try:
                response = agent.run(user_question)
                st.subheader("Agent's Answer")
                st.info(response)
            except Exception as e:
                st.error(f"The agent encountered an error: {e}")


# ==============================================================================
# 4. MAIN APPLICATION FLOW
# ==============================================================================

def main():
    """Main function to run the Streamlit application."""
    st.set_page_config(page_title="Hybrid Data Analysis Agent", layout="wide")
    st.title("Automated Analysis & Interactive AI Agent")
    st.write("Upload a file for an automated summary, then ask follow-up questions to the AI agent.")

    llm = initialize_llm()
    uploaded_file = st.file_uploader("Upload your Excel or CSV file", type=["xlsx", "xls", "csv"])

    if uploaded_file:
        df_original = read_file_to_df(uploaded_file)
        if df_original is not None:
            # Step 1: Clean Data
            st.header("Step 1: Data Cleaning")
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
            initialize_and_run_agent(df_clean, llm)

            st.caption("This app uses an AI agent that executes code. Do not upload sensitive data.")
    else:
        st.info("Upload a file to begin.")


if __name__ == "__main__":
    main()

