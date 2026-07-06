import pandas as pd
import numpy as np
import sys
from io import StringIO
import re
import json

class InsightGeneratorAgent:
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.client = None
        if api_key:
            try:
                # Try new google-genai client first
                from google import genai
                self.client = genai.Client(api_key=api_key)
                self.use_new_sdk = True
            except Exception:
                try:
                    # Fallback to google-generativeai
                    import google.generativeai as genai
                    genai.configure(api_key=api_key)
                    self.client = genai.GenerativeModel("gemini-2.5-flash")
                    self.use_new_sdk = False
                except Exception:
                    self.client = None

    def call_gemini(self, prompt: str, system_instruction: str = None) -> str:
        """Helper to invoke Gemini LLM with the provided prompt."""
        if not self.client:
            return ""
        
        try:
            if self.use_new_sdk:
                # Using google-genai
                config = {}
                if system_instruction:
                    from google.genai import types
                    config = types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.2,
                    )
                response = self.client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt,
                    config=config
                )
                return response.text
            else:
                # Using google-generativeai
                # The legacy client doesn't support system_instruction directly in some models,
                # so we append it or use the model config if supported.
                import google.generativeai as genai
                model = genai.GenerativeModel(
                    model_name="gemini-2.5-flash",
                    generation_config={"temperature": 0.2}
                )
                full_prompt = f"{system_instruction}\n\n{prompt}" if system_instruction else prompt
                response = model.generate_content(full_prompt)
                return response.text
        except Exception as e:
            return f"Error contacting Gemini API: {str(e)}"

    def execute_pandas_code(self, code_str: str, df: pd.DataFrame):
        """
        Executes generated Pandas code locally and captures results.
        """
        import plotly.express as px
        import plotly.graph_objects as go
        
        old_stdout = sys.stdout
        redirected_output = sys.stdout = StringIO()
        
        local_vars = {
            'df': df.copy(),
            'pd': pd,
            'np': np,
            'px': px,
            'go': go,
            'result_fig': None,
            'result_df': None
        }
        
        error_msg = None
        try:
            # Strip markdown code blocks if any
            clean_code = code_str
            if "```python" in clean_code:
                clean_code = re.search(r'```python\s*(.*?)\s*```', clean_code, re.DOTALL).group(1)
            elif "```" in clean_code:
                clean_code = re.search(r'```\s*(.*?)\s*```', clean_code, re.DOTALL).group(1)
                
            exec(clean_code, {}, local_vars)
        except Exception as e:
            error_msg = str(e)
        finally:
            sys.stdout = old_stdout
            
        captured_print = redirected_output.getvalue()
        
        # Look for a Plotly figure in the variables
        fig = local_vars.get('result_fig')
        if fig is None:
            for k, v in local_vars.items():
                if isinstance(v, go.Figure):
                    fig = v
                    break
                    
        # Look for a resulting DataFrame
        res_df = local_vars.get('result_df')
        if res_df is None:
            for k, v in local_vars.items():
                # Avoid returning the input df copy
                if isinstance(v, pd.DataFrame) and k != 'df':
                    res_df = v
                    break
                    
        return {
            'stdout': captured_print,
            'figure': fig,
            'dataframe': res_df,
            'error': error_msg
        }

    def generate_nlq_response(self, query: str, df: pd.DataFrame):
        """
        Processes a natural language query: generates code via LLM, runs it, and reports back.
        """
        if not self.api_key or not self.client:
            return self._heuristic_nlq_fallback(query, df)
            
        # Build schema context for LLM
        schema_summary = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            sample_vals = df[col].dropna().head(3).tolist()
            schema_summary.append(f"- Column '{col}' (type: {dtype}), sample values: {sample_vals}")
        schema_text = "\n".join(schema_summary)
        
        system_instruction = (
            "You are a Senior Data Analyst AI. Your job is to write Python code using pandas and plotly.express "
            "to answer user queries about a dataframe named `df`.\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "1. You must respond ONLY with a valid raw JSON object. Do not include markdown code block syntax (like ```json) in your overall response, just the JSON text.\n"
            "2. The JSON object must contain two keys:\n"
            "   - 'code': A string containing valid Python code. The dataframe is available as `df`. If the query requires a chart, create a Plotly figure and save it to the variable `result_fig`. If the query yields a summary dataframe, save it to `result_df`. Print any text answers to stdout using `print()`.\n"
            "   - 'explanation': A short, friendly, bulleted explanation of what the analysis shows.\n"
            "3. Make sure all variables are initialized properly. Do not assume imports other than pandas as pd, numpy as np, plotly.express as px, and plotly.graph_objects as go.\n"
            "4. If you cannot answer the query with the data provided, write code that prints an error message."
        )
        
        prompt = (
            f"Here is the dataframe schema and sample values:\n{schema_text}\n\n"
            f"Dataset dimensions: {df.shape[0]} rows, {df.shape[1]} columns.\n\n"
            f"User Query: {query}\n\n"
            "Generate the JSON response containing 'code' and 'explanation'."
        )
        
        raw_response = self.call_gemini(prompt, system_instruction)
        
        try:
            # Clean JSON string if LLM returned markdown wrapped block anyway
            cleaned_json = raw_response.strip()
            if cleaned_json.startswith("```json"):
                cleaned_json = re.search(r'```json\s*(.*?)\s*```', cleaned_json, re.DOTALL).group(1)
            elif cleaned_json.startswith("```"):
                cleaned_json = re.search(r'```\s*(.*?)\s*```', cleaned_json, re.DOTALL).group(1)
            
            res_dict = json.loads(cleaned_json)
            code = res_dict.get('code', '')
            explanation = res_dict.get('explanation', '')
            
            # Execute
            exec_results = self.execute_pandas_code(code, df)
            
            return {
                'explanation': explanation,
                'code': code,
                'stdout': exec_results['stdout'],
                'figure': exec_results['figure'],
                'dataframe': exec_results['dataframe'],
                'error': exec_results['error']
            }
        except Exception as e:
            return {
                'explanation': "I generated code to answer your question, but encountered an error parsing the response.",
                'code': raw_response,
                'stdout': "",
                'figure': None,
                'dataframe': None,
                'error': f"Parsing/Execution error: {str(e)}"
            }

    def generate_dataset_summary_insights(self, df: pd.DataFrame, kpis: dict, warnings: list):
        """
        Generates automatic descriptive insights about the entire dataset.
        """
        if not self.api_key or not self.client:
            return self._heuristic_summary_insights(df, kpis, warnings)
            
        kpi_summary = "\n".join([f"- {k}: {v['format']} ({v['desc']})" for k, v in kpis.items()])
        warning_summary = "\n".join([f"- Column '{w['column']}': {w['type']} - {w['message']}" for w in warnings])
        
        prompt = (
            f"You are a Lead Business Intelligence Analyst. Provide an executive summary of this dataset.\n\n"
            f"Dimensions: {df.shape[0]} rows, {df.shape[1]} columns.\n"
            f"Calculated KPIs:\n{kpi_summary}\n\n"
            f"Data Quality Warnings:\n{warning_summary}\n\n"
            "Format your response as a Markdown report with the following sections:\n"
            "### Executive Summary\n(A paragraph outlining what this dataset is, its overall health, and major takeaways)\n"
            "### Key Trends & Anomalies\n(Bullet points highlighting notable trends, outliers, or warning flags in the data)\n"
            "### Strategic Takeaway\n(A concluding sentence on the primary business lever indicated by this data)"
        )
        
        return self.call_gemini(prompt, "You are a highly analytical business consultant. Return clean markdown.")

    def _heuristic_nlq_fallback(self, query: str, df: pd.DataFrame):
        """
        A rule-based query parser when no Gemini API Key is available.
        """
        query_lower = query.lower()
        
        # Check standard questions
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        response = {
            'explanation': "*(Demo Mode - Fallback Interpreter)*\nConfigure your Google Gemini API Key in the sidebar to enable full arbitrary natural language questions!",
            'code': "# Local fallback execution\n",
            'stdout': "",
            'figure': None,
            'dataframe': None,
            'error': None
        }
        
        if 'missing' in query_lower or 'null' in query_lower:
            nulls = df.isnull().sum()
            nulls = nulls[nulls > 0]
            if len(nulls) > 0:
                response['dataframe'] = pd.DataFrame({'Missing Count': nulls})
                response['stdout'] = "Found missing values in the columns above."
            else:
                response['stdout'] = "No missing values found in the dataset!"
            return response
            
        elif 'shape' in query_lower or 'rows' in query_lower or 'columns' in query_lower:
            response['stdout'] = f"The dataset has {df.shape[0]} rows and {df.shape[1]} columns."
            return response
            
        elif 'total' in query_lower or 'sum' in query_lower:
            for col in numeric_cols:
                if col.lower() in query_lower:
                    tot = df[col].sum()
                    response['stdout'] = f"The sum of '{col}' is: {tot:,.2f}"
                    return response
            if len(numeric_cols) > 0:
                col = numeric_cols[0]
                tot = df[col].sum()
                response['stdout'] = f"The sum of '{col}' (first numerical column) is: {tot:,.2f}"
                return response
                
        # Default fallback message
        response['stdout'] = f"I understood your question, but in Demo Mode I am limited to pre-set queries (e.g. 'show missing values', 'how many rows', 'total [numeric column]'). Add a Gemini API Key to chat naturally."
        return response

    def _heuristic_summary_insights(self, df: pd.DataFrame, kpis: dict, warnings: list):
        """
        A heuristic-based executive summary when no Gemini API Key is available.
        """
        num_rows, num_cols = df.shape
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        kpi_html = ""
        for name, info in list(kpis.items())[:3]:
            kpi_html += f"- **{name}**: {info['format']}\n"
            
        warning_str = ""
        if warnings:
            for w in warnings[:3]:
                warning_str += f"- **{w['column']} ({w['type']})**: {w['message']}\n"
        else:
            warning_str = "- No critical data quality issues detected!\n"
            
        # Identify possible correlations
        corr_info = ""
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr()
            # Find strongest non-perfect correlation
            np.fill_diagonal(corr.values, 0)
            max_corr_idx = corr.abs().stack().idxmax()
            val = corr.loc[max_corr_idx]
            corr_info = f"The strongest numerical correlation is between **{max_corr_idx[0]}** and **{max_corr_idx[1]}** (r = {val:.2f})."
        else:
            corr_info = "Not enough numerical variables to compute feature correlation."
            
        summary = (
            "### Executive Summary\n"
            f"The uploaded dataset contains **{num_rows:,}** rows and **{num_cols}** columns. "
            "Automated domain detection has parsed and calculated key business metrics for this data. "
            "Review key performance indicators and quality alerts below to guide operational improvements.\n\n"
            "### Key Trends & Anomalies\n"
            f"{kpi_html}\n"
            f"{warning_str}\n"
            f"- **Feature Associations**: {corr_info}\n\n"
            "### Strategic Takeaway\n"
            "**Recommendation**: Clean outstanding missing data alerts and examine numerical distributions to optimize forecasting models. *Enable LLM features in the sidebar for customized strategic advice.*"
        )
        return summary
