import pandas as pd
import json
import re

class RecommendationEngine:
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.client = None
        if api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=api_key)
                self.use_new_sdk = True
            except Exception:
                try:
                    import google.generativeai as genai
                    genai.configure(api_key=api_key)
                    self.client = genai.GenerativeModel("gemini-2.5-flash")
                    self.use_new_sdk = False
                except Exception:
                    self.client = None

    def call_gemini(self, prompt: str, system_instruction: str = None) -> str:
        if not self.client:
            return ""
        try:
            if self.use_new_sdk:
                from google.genai import types
                config = types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3
                )
                response = self.client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt,
                    config=config
                )
                return response.text
            else:
                import google.generativeai as genai
                model = genai.GenerativeModel(
                    model_name="gemini-2.5-flash",
                    generation_config={"temperature": 0.3}
                )
                full_prompt = f"{system_instruction}\n\n{prompt}" if system_instruction else prompt
                response = model.generate_content(full_prompt)
                return response.text
        except Exception:
            return ""

    def generate_recommendations(self, df: pd.DataFrame, kpis: dict, warnings: list, domain: str):
        """
        Generates strategic business recommendations based on data metrics.
        """
        if not self.api_key or not self.client:
            return self._heuristic_recommendation_fallback(kpis, warnings, domain)
            
        kpi_summary = "\n".join([f"- {k}: {v['format']} ({v['desc']})" for k, v in kpis.items()])
        warning_summary = "\n".join([f"- Column '{w['column']}': {w['type']} - {w['message']}" for w in warnings])
        
        system_instruction = (
            "You are an Elite McKinsey Business Consultant. Your job is to output strategic, data-driven "
            "recommendations based on a company's data metrics and warnings.\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "1. You must respond ONLY with a valid raw JSON list of objects. Do not include markdown code block syntax (like ```json) in your overall response, just the JSON text.\n"
            "2. The JSON list must contain precisely 4 recommendation objects. Each object must have these EXACT keys:\n"
            "   - 'title': A short, action-oriented title.\n"
            "   - 'description': A detailed analysis explaining WHY this recommendation is made based on the data.\n"
            "   - 'domain': The business domain affected (e.g., Marketing, Sales, Operations, Finance, Product, SaaS).\n"
            "   - 'impact': The estimated business impact. Must be 'High', 'Medium', or 'Low'.\n"
            "   - 'ease': The ease of implementation. Must be 'Easy', 'Medium', or 'Hard'.\n"
            "   - 'action_step': A specific, immediate implementation step the user should take."
        )
        
        prompt = (
            f"Here is the context about the dataset:\n"
            f"Business Domain: {domain.upper()}\n"
            f"Dimensions: {df.shape[0]} rows, {df.shape[1]} columns.\n\n"
            f"Calculated KPIs:\n{kpi_summary}\n\n"
            f"Data Quality Warnings:\n{warning_summary}\n\n"
            "Generate the JSON list containing 4 recommendations."
        )
        
        raw_response = self.call_gemini(prompt, system_instruction)
        
        try:
            cleaned_json = raw_response.strip()
            if cleaned_json.startswith("```json"):
                cleaned_json = re.search(r'```json\s*(.*?)\s*```', cleaned_json, re.DOTALL).group(1)
            elif cleaned_json.startswith("```"):
                cleaned_json = re.search(r'```\s*(.*?)\s*```', cleaned_json, re.DOTALL).group(1)
                
            recs = json.loads(cleaned_json)
            # Ensure it is a list
            if isinstance(recs, list) and len(recs) > 0:
                return recs
        except Exception:
            pass
            
        # Fallback if LLM failed to return valid JSON
        return self._heuristic_recommendation_fallback(kpis, warnings, domain)

    def _heuristic_recommendation_fallback(self, kpis: dict, warnings: list, domain: str):
        """
        A rule-based recommendation generator when no Gemini API Key is available.
        """
        recs = []
        
        # Analyze warnings
        has_missing = any(w['type'] == 'High Missingness' for w in warnings)
        has_duplicates = any(w['type'] == 'Duplicate Rows' for w in warnings)
        
        if has_missing:
            recs.append({
                'title': 'Execute Data Quality & Imputation Pipeline',
                'description': 'The dataset contains significant missing values which skew metric averages and impair forecasting model precision.',
                'domain': 'Operations',
                'impact': 'Medium',
                'ease': 'Easy',
                'action_step': 'Utilize the Data Cleaning tab to impute missing columns using Mean/Median values or filter out records with high null density.'
            })
            
        if has_duplicates:
            recs.append({
                'title': 'Deduplicate Database Records',
                'description': 'Duplicate entries in your database skew transactional counts, inflate totals, and lead to inaccurate business summaries.',
                'domain': 'Finance / Operations',
                'impact': 'Medium',
                'ease': 'Easy',
                'action_step': 'Apply the "Remove Duplicates" step in the Data Cleaning tab before exporting reports to stakeholders.'
            })

        if domain == 'sales':
            aov = kpis.get('Average Order Value (AOV)', {}).get('value', 0)
            upt = kpis.get('Units per Transaction (UPT)', {}).get('value', 0)
            
            recs.append({
                'title': 'Optimize Pricing Bundles & Cross-Selling',
                'description': f'Your Average Order Value is {kpis.get("Average Order Value (AOV)", {}).get("format", "$0.00")}. Increasing this can significantly boost bottom-line margins without expanding marketing spend.',
                'domain': 'Marketing / Sales',
                'impact': 'High',
                'ease': 'Medium',
                'action_step': 'Introduce dynamic cross-sell bundles at checkout (e.g., "Frequently Bought Together") to increase item count per transaction.'
            })
            
            recs.append({
                'title': 'Targeted High-Margin Segment Promotion',
                'description': 'Different product categories contribute differently to overall revenue. High-revenue categories represent the core of the business and must be defended.',
                'domain': 'Marketing',
                'impact': 'High',
                'ease': 'Medium',
                'action_step': 'Filter sales by high-margin categories and launch targeted promotional campaigns for return customers in those sub-segments.'
            })
            
            if len(recs) < 4:
                recs.append({
                    'title': 'Implement Sales Velocity Forecasting',
                    'description': 'Fluctuations in weekly transaction counts pose supply chain and scheduling challenges. Accurate forecasting helps prepare operations.',
                    'domain': 'Operations / Sales',
                    'impact': 'Medium',
                    'ease': 'Medium',
                    'action_step': 'Navigate to the Forecasting tab, configure weekly aggregations, and utilize the forecast trend to plan inventory cycles.'
                })
                
        elif domain == 'saas':
            churn = kpis.get('Churn Rate', {}).get('value', 0)
            ltv = kpis.get('Estimated Customer LTV', {}).get('value', 0)
            
            recs.append({
                'title': 'Proactive Churn Intervention Campaign',
                'description': f'Your churn rate is {kpis.get("Churn Rate", {}).get("format", "0.00%")}. Lowering churn is the highest lever for expanding SaaS compounding growth.',
                'domain': 'Product / Customer Success',
                'impact': 'High',
                'ease': 'Hard',
                'action_step': 'Identify key drop-off behaviors (e.g. low usage in last 14 days) and direct customer success agents to initiate engagement checks.'
            })
            
            recs.append({
                'title': 'Optimize Expansion Revenue & Pricing Tiers',
                'description': 'Customer lifetime value can be maximized by offering clear upward migration paths to premium subscriptions.',
                'domain': 'Product / Finance',
                'impact': 'High',
                'ease': 'Medium',
                'action_step': 'Introduce usage-based triggers in pricing tiers that prompt growing users to transition to higher tiers organically.'
            })
            
            if len(recs) < 4:
                recs.append({
                    'title': 'Enhance Customer Onboarding Experience',
                    'description': 'Early churn is often driven by failure to reach "aha!" moments within the first week of signup.',
                    'domain': 'Product',
                    'impact': 'Medium',
                    'ease': 'Medium',
                    'action_step': 'Review the first-day user path, simplify onboarding forms, and embed helpful tutorial tooltips.'
                })
                
        elif domain == 'operations':
            oos = kpis.get('Out of Stock Rate', {}).get('value', 0)
            lead = kpis.get('Average Lead Time', {}).get('value', 0)
            
            recs.append({
                'title': 'Establish Safety Stock Reorder Thresholds',
                'description': f'Out of stock rate sits at {kpis.get("Out of Stock Rate", {}).get("format", "0.00%")}. Under-stocking results in lost sales and degraded customer satisfaction.',
                'domain': 'Operations / Supply Chain',
                'impact': 'High',
                'ease': 'Medium',
                'action_step': 'Implement a dynamic reorder-point formula: (Average Daily Sales * Lead Time) + Safety Stock for high-velocity SKUs.'
            })
            
            recs.append({
                'title': 'Supplier Diversification Plan',
                'description': f'Average replenishment lead time is {kpis.get("Average Lead Time", {}).get("format", "0.0 days")}. Single-supplier dependencies pose high logistics risks.',
                'domain': 'Operations',
                'impact': 'Medium',
                'ease': 'Hard',
                'action_step': 'Onboard secondary regional suppliers for core items to mitigate delivery delays and price volatility.'
            })
            
            if len(recs) < 4:
                recs.append({
                    'title': 'Warehouse Storage Efficiency Audit',
                    'description': 'Slow-moving SKUs consume valuable physical footprint and inflate holding costs.',
                    'domain': 'Operations',
                    'impact': 'Low',
                    'ease': 'Easy',
                    'action_step': 'Perform an ABC inventory analysis, allocating premium shelving to fast-moving (Category A) SKUs.'
                })
                
        else: # general / fallback
            recs.append({
                'title': 'Establish Centralized Metric Dashboarding',
                'description': 'Fragmented reports delay decision-making. Aggregating numerical features in one centralized platform provides immediate visibility.',
                'domain': 'Operations / Management',
                'impact': 'High',
                'ease': 'Easy',
                'action_step': 'Create standard monthly reporting routines based on the metrics generated by the KPI scorecard.'
            })
            
            recs.append({
                'title': 'Establish Correlation Monitoring Routines',
                'description': 'Identifying associations between variables helps isolate primary business drivers.',
                'domain': 'Product / Strategy',
                'impact': 'Medium',
                'ease': 'Medium',
                'action_step': 'Monitor correlation matrices regularly to see if operational variables (like discounts) associate with revenue spikes.'
            })
            
        # Ensure we always return exactly 4 recommendations
        while len(recs) < 4:
            recs.append({
                'title': 'Automate Data Refresh Pipelines',
                'description': 'Manual excel uploads are time-consuming and prevent real-time analytics tracking.',
                'domain': 'Technology',
                'impact': 'Low',
                'ease': 'Hard',
                'action_step': 'Migrate local file spreadsheets into cloud databases (like Snowflake or PostgreSQL) and link to automated refresh tools.'
            })
            
        return recs[:4]
