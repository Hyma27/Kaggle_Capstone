import streamlit as st
import pandas as pd
import numpy as np
import os
from io import BytesIO

# Import custom utility agents
from utils.data_cleaning import DataCleaningAgent, auto_detect_types
from utils.data_profiling import DataProfilingAgent
from utils.dashboard_generator import DashboardGenerator
from utils.kpi_calculator import KPICalculator
from utils.insight_generator import InsightGeneratorAgent
from utils.forecaster import ForecastAgent
from utils.recommendation_engine import RecommendationEngine
from utils.report_generator import PDFReportGenerator

# 1. Page Configuration & Custom CSS Styling
st.set_page_config(
    page_title="AI-Powered Business Analytics Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Google Fonts and dark mode glassmorphic styling
custom_css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', 'Outfit', sans-serif;
}

/* Glassmorphic Cards */
.metric-card {
    background: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    transition: all 0.3s ease;
    margin-bottom: 20px;
}

.metric-card:hover {
    border-color: rgba(99, 102, 241, 0.4);
    box-shadow: 0 12px 40px 0 rgba(99, 102, 241, 0.15);
    transform: translateY(-2px);
}

.metric-title {
    font-size: 14px;
    color: #94A3B8;
    text-transform: uppercase;
    font-weight: 600;
    letter-spacing: 0.05em;
    margin-bottom: 8px;
}

.metric-value {
    font-size: 32px;
    color: #F8FAFC;
    font-weight: 700;
    margin-bottom: 4px;
}

.metric-desc {
    font-size: 11.5px;
    color: #64748B;
}

/* Recommendation Cards */
.rec-card {
    background: rgba(15, 23, 42, 0.5);
    border-left: 5px solid #6366F1;
    border-top: 1px solid rgba(255, 255, 255, 0.05);
    border-right: 1px solid rgba(255, 255, 255, 0.05);
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 0 12px 12px 0;
    padding: 20px;
    margin-bottom: 15px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}

.badge {
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    display: inline-block;
    margin-right: 8px;
}

.badge-high { background: rgba(244, 63, 94, 0.15); color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.3); }
.badge-med { background: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.3); }
.badge-low { background: rgba(59, 130, 246, 0.15); color: #60A5FA; border: 1px solid rgba(59, 130, 246, 0.3); }
.badge-easy { background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.3); }

/* Sidebar adjustments */
.sidebar .sidebar-content {
    background: #0F172A;
}

/* Tab labels styling */
.stTabs [data-baseweb="tab"] {
    font-size: 16px;
    font-weight: 600;
    padding: 12px 20px;
}

/* Custom banners */
.header-banner {
    background: linear-gradient(135deg, #1E1B4B 0%, #311042 50%, #0F172A 100%);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 20px;
    padding: 40px 30px;
    margin-bottom: 30px;
    position: relative;
    overflow: hidden;
}

.header-banner::after {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(99, 102, 241, 0.2) 0%, rgba(99, 102, 241, 0) 70%);
    border-radius: 50%;
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# 2. Session State Initialization
if 'raw_df' not in st.session_state:
    st.session_state.raw_df = None
if 'cleaned_df' not in st.session_state:
    st.session_state.cleaned_df = None
if 'cleaning_agent' not in st.session_state:
    st.session_state.cleaning_agent = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'manual_kpi_mappings' not in st.session_state:
    st.session_state.manual_kpi_mappings = {}

# 3. Sidebar Panel (Key Configurations & Filters)
st.sidebar.markdown("### 🛠 Configuration Hub")

# Gemini API configuration
api_key_input = st.sidebar.text_input(
    "Google Gemini API Key", 
    type="password",
    value=os.environ.get("GEMINI_API_KEY", ""),
    help="Unlock AI Chat queries, narrative summaries, and strategic consulting suggestions using Google Gemini models."
)

# File Uploader
uploaded_file = st.sidebar.file_uploader(
    "Upload Business Dataset",
    type=["csv", "xlsx", "json"],
    help="Supports sales ledger data, customer lists, inventory stock logs, subscription details, etc."
)

# Handle file ingestion
if uploaded_file is not None:
    try:
        file_ext = os.path.splitext(uploaded_file.name)[1].lower()
        if file_ext == '.csv':
            df_in = pd.read_csv(uploaded_file)
        elif file_ext in ['.xls', '.xlsx']:
            df_in = pd.read_excel(uploaded_file)
        elif file_ext == '.json':
            df_in = pd.read_json(uploaded_file)
            
        # Store original data if not loaded or if a new file is uploaded
        if st.session_state.raw_df is None or not st.session_state.raw_df.equals(df_in):
            st.session_state.raw_df = df_in.copy()
            st.session_state.cleaned_df = df_in.copy()
            st.session_state.cleaning_agent = DataCleaningAgent(st.session_state.raw_df)
            st.session_state.chat_history = [] # Reset chat for new dataset
            st.session_state.manual_kpi_mappings = {}
            st.toast(f"✅ Ingested {uploaded_file.name} successfully!")
    except Exception as e:
        st.sidebar.error(f"Error loading file: {str(e)}")

# Sidebar Global Slice Filters
filtered_df = None
if st.session_state.cleaned_df is not None:
    st.sidebar.markdown("### 🔍 Global Slice Filters")
    df_to_filter = st.session_state.cleaned_df.copy()
    
    # Identify low cardinality categorical columns for slicing
    slice_cols = []
    for col in df_to_filter.columns:
        if isinstance(df_to_filter[col].dtype, pd.CategoricalDtype) or df_to_filter[col].dtype == 'object':
            distinct = df_to_filter[col].nunique()
            if 1 < distinct < 15: # Good candidates for sidebar filtering
                slice_cols.append(col)
                
    filters = {}
    for col in slice_cols[:3]: # Limit to first 3 filter columns
        vals = ["All"] + sorted(df_to_filter[col].dropna().unique().astype(str).tolist())
        selected_val = st.sidebar.selectbox(f"Filter by {col}", vals)
        if selected_val != "All":
            filters[col] = selected_val
            
    # Apply dynamic subsetting
    filtered_df = df_to_filter
    for col, val in filters.items():
        filtered_df = filtered_df[filtered_df[col].astype(str) == val]
        
    st.sidebar.caption(f"Subset records: {len(filtered_df):,} of {len(df_to_filter):,}")
    
# Main Layout Banner
st.markdown(
    """
    <div class="header-banner">
        <h1 style="color:#FFFFFF; margin:0 0 10px 0; font-size:32px; font-weight:700;">📊 AI-Powered Business Analytics Agent</h1>
        <p style="color:#CBD5E1; margin:0; font-size:16px; font-weight:400; max-width: 800px;">
            A unified virtual business intelligence analyst. Automatically clean missing values, construct visual dashboards, 
            evaluate core business KPIs, forecast future values, and extract AI-generated recommendations.
        </p>
    </div>
    """, 
    unsafe_allow_html=True
)

if st.session_state.cleaned_df is None:
    # Welcome / Call to Action Page
    st.info("👋 Welcome! Please upload a dataset in the sidebar (CSV, Excel, or JSON) to initiate automated business intelligence workflows.")
    
    # Present a visual schema of what the agent will do
    st.markdown("### Agent Processing Pipeline")
    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title" style="color:#6366F1;">1. Ingestion & Quality Cleaning</div>
                <div style="font-size:14px; color:#E2E8F0; margin-top:8px;">
                    Upload sheets and inspect structure. The <b>Data Cleaning Agent</b> imputes null values, rectifies datatypes, 
                    deduplicates records, and resolves numerical outliers interactively.
                </div>
            </div>
            """, unsafe_allow_html=True
        )
    with cols[1]:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title" style="color:#3B82F6;">2. Dynamic Profiling & KPIs</div>
                <div style="font-size:14px; color:#E2E8F0; margin-top:8px;">
                    The <b>Data Profiling Agent</b> identifies data quality warning flags. The <b>KPI Agent</b> auto-detects the 
                    business domain (Retail, SaaS, Ops) to calculate performance indicators.
                </div>
            </div>
            """, unsafe_allow_html=True
        )
    with cols[2]:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title" style="color:#F43F5E;">3. Forecasting & Recommendations</div>
                <div style="font-size:14px; color:#E2E8F0; margin-top:8px;">
                    Fit Holt-Winters time-series models to extrapolate future demand. Use the <b>Insight & Recommendation Agents</b> 
                    driven by Gemini to ask questions and generate strategic consulting briefs.
                </div>
            </div>
            """, unsafe_allow_html=True
        )
else:
    # Master application workspace - Multi-tab coordination
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🧹 Clean & Profile", 
        "📈 Interactive Dashboard", 
        "🎯 Business KPIs", 
        "💬 AI Analytics Chat", 
        "🔮 Time Series Forecasting",
        "💡 Strategic Recommendations",
        "📥 Report Exporter"
    ])
    
    # -------------------------------------------------------------
    # TAB 1: DATA CLEANING & PROFILING
    # -------------------------------------------------------------
    with tab1:
        st.markdown("### 🧹 Data Cleaning & Profiling Workbench")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("##### Cleaning Operations")
            
            # Reset Button
            if st.button("🔄 Reset to Original Data", use_container_width=True):
                st.session_state.cleaning_agent.reset()
                st.session_state.cleaned_df = st.session_state.raw_df.copy()
                st.toast("Data reset to original uploaded file.")
                st.rerun()
                
            # Remove duplicates
            if st.button("👥 Remove Duplicate Rows", use_container_width=True):
                diff = st.session_state.cleaning_agent.remove_duplicates()
                st.session_state.cleaned_df = st.session_state.cleaning_agent.current_df.copy()
                if diff > 0:
                    st.success(f"Removed {diff} duplicate rows!")
                    st.rerun()
                else:
                    st.info("No duplicates found.")
            
            st.markdown("---")
            
            # Missing value imputation
            st.markdown("⚙ **Missing Values Imputer**")
            impute_col = st.selectbox("Select Column to Fill", st.session_state.cleaned_df.columns, key="impute_col")
            null_count = st.session_state.cleaned_df[impute_col].isnull().sum()
            st.caption(f"Current nulls: {null_count}")
            
            strategy = st.selectbox("Imputation Strategy", [
                "drop_rows", "mean", "median", "mode", "constant", "ffill", "bfill"
            ])
            
            const_val = None
            if strategy == "constant":
                const_val = st.text_input("Enter Constant Value")
                
            if st.button("Apply Imputation", use_container_width=True):
                if null_count == 0:
                    st.warning("Column has no missing values.")
                else:
                    st.session_state.cleaning_agent.handle_missing_values(impute_col, strategy, const_val)
                    st.session_state.cleaned_df = st.session_state.cleaning_agent.current_df.copy()
                    st.success(f"Applied {strategy} to '{impute_col}'!")
                    st.rerun()
                    
            st.markdown("---")
            
            # Datatype convert
            st.markdown("⚙ **Type Conversion**")
            conv_col = st.selectbox("Select Column to Convert", st.session_state.cleaned_df.columns, key="conv_col")
            curr_type = str(st.session_state.cleaned_df[conv_col].dtype)
            st.caption(f"Current Type: {curr_type}")
            
            target_type = st.selectbox("Target Type", ["numeric", "date", "categorical", "text"])
            if st.button("Convert Type", use_container_width=True):
                st.session_state.cleaning_agent.convert_datatype(conv_col, target_type)
                st.session_state.cleaned_df = st.session_state.cleaning_agent.current_df.copy()
                st.success(f"Converted '{conv_col}' to {target_type}!")
                st.rerun()
                
            st.markdown("---")
            
            # Outlier removal
            st.markdown("⚙ **Outlier Treatment**")
            num_cols = st.session_state.cleaned_df.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols:
                outlier_col = st.selectbox("Select Numerical Column", num_cols, key="outlier_col")
                outlier_method = st.selectbox("Detection Method", ["iqr", "zscore"])
                outlier_action = st.selectbox("Curing Action", ["clip", "drop"])
                outlier_threshold = st.slider("Threshold Factor (std dev or IQR factor)", 1.0, 4.0, 1.5, 0.1)
                
                if st.button("Process Outliers", use_container_width=True):
                    st.session_state.cleaning_agent.handle_outliers(outlier_col, outlier_method, outlier_action, outlier_threshold)
                    st.session_state.cleaned_df = st.session_state.cleaning_agent.current_df.copy()
                    st.success(f"Processed outliers in '{outlier_col}'!")
                    st.rerun()
            else:
                st.caption("No numerical columns available for outlier detection.")
                
        with col2:
            st.markdown("##### Profiling & Quality Overview")
            
            # Display high level stats
            overview = DataProfilingAgent.get_dataset_overview(st.session_state.cleaned_df)
            
            c_overview = st.columns(4)
            c_overview[0].metric("Total Rows", f"{overview['num_rows']:,}")
            c_overview[1].metric("Total Columns", f"{overview['num_cols']}")
            c_overview[2].metric("Duplicate Rows", f"{overview['duplicate_rows']}")
            c_overview[3].metric("Cells Missing", f"{overview['total_missing']} ({overview['pct_missing']:.1f}%)")
            
            st.markdown("##### Columns Profile")
            profile_df = DataProfilingAgent.get_column_profiles(st.session_state.cleaned_df)
            st.dataframe(profile_df, use_container_width=True)
            
            # Quality Warnings
            st.markdown("##### ⚠️ Data Quality Alerts")
            warnings = DataProfilingAgent.get_data_quality_warnings(st.session_state.cleaned_df)
            if warnings:
                for w in warnings:
                    severity_color = "🔴" if w['severity'] == "High" else ("🟡" if w['severity'] == "Medium" else "🔵")
                    st.markdown(f"{severity_color} **{w['column']}** [{w['type']}]: {w['message']}")
            else:
                st.success("✔ All quality checks passed successfully!")
                
            # Audit log
            st.markdown("##### 📝 Cleaning Audit Trail")
            audit_log = st.session_state.cleaning_agent.get_audit_summary()
            if audit_log:
                audit_df = pd.DataFrame(audit_log)
                st.table(audit_df)
            else:
                st.caption("No modifications have been performed yet.")

    # -------------------------------------------------------------
    # TAB 2: INTERACTIVE DASHBOARD
    # -------------------------------------------------------------
    with tab2:
        st.markdown("### 📈 Interactive Custom Visualizations")
        
        # Grid parameters
        db_cols = st.columns([1, 3])
        
        with db_cols[0]:
            st.markdown("##### Chart Settings")
            chart_type = st.selectbox("Chart Type", [
                "Bar Chart", "Line Chart", "Scatter Plot", "Pie Chart", "Box Plot", "Histogram", "Correlation Heatmap"
            ])
            
            # Dynamic variables selectboxes based on inputs
            all_columns = filtered_df.columns.tolist()
            numeric_columns = filtered_df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_columns = filtered_df.select_dtypes(exclude=[np.number]).columns.tolist()
            
            x_var = None
            y_var = None
            color_var = None
            size_var = None
            
            if chart_type != "Correlation Heatmap":
                x_var = st.selectbox("X Axis Column", all_columns)
                
            if chart_type in ["Bar Chart", "Line Chart", "Scatter Plot", "Box Plot"]:
                y_var = st.selectbox("Y Axis Column (Value)", numeric_columns)
                
            if chart_type in ["Bar Chart", "Line Chart", "Scatter Plot", "Box Plot"]:
                color_var = st.selectbox("Color Group Variable (Optional)", ["None"] + all_columns)
                color_var = None if color_var == "None" else color_var
                
            if chart_type == "Scatter Plot":
                size_var = st.selectbox("Size Dimension Variable (Optional)", ["None"] + numeric_columns)
                size_var = None if size_var == "None" else size_var
                
            if chart_type == "Pie Chart":
                y_var = st.selectbox("Slice Value Column (Summed)", numeric_columns)
                
            if chart_type == "Histogram":
                bins_count = st.slider("Bin Count", 5, 100, 30)
                
        with db_cols[1]:
            st.markdown(f"##### {chart_type}")
            try:
                fig = None
                if chart_type == "Bar Chart":
                    fig = DashboardGenerator.create_bar_chart(filtered_df, x_var, y_var, color_var)
                elif chart_type == "Line Chart":
                    fig = DashboardGenerator.create_line_chart(filtered_df, x_var, y_var, color_var)
                elif chart_type == "Scatter Plot":
                    fig = DashboardGenerator.create_scatter_plot(filtered_df, x_var, y_var, color_var, size_var)
                elif chart_type == "Pie Chart":
                    fig = DashboardGenerator.create_pie_chart(filtered_df, x_var, y_var)
                elif chart_type == "Box Plot":
                    fig = DashboardGenerator.create_box_plot(filtered_df, x_var, y_var, color_var)
                elif chart_type == "Histogram":
                    fig = DashboardGenerator.create_histogram(filtered_df, x_var, bins_count)
                elif chart_type == "Correlation Heatmap":
                    corr_df = DataProfilingAgent.get_correlation_matrix(filtered_df)
                    if corr_df is not None:
                        fig = DashboardGenerator.create_correlation_heatmap(corr_df)
                    else:
                        st.warning("Not enough numerical columns to display correlation.")
                        
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Could not generate visual: {str(e)}")

    # -------------------------------------------------------------
    # TAB 3: BUSINESS KPIs
    # -------------------------------------------------------------
    with tab3:
        st.markdown("### 🎯 Automatic Business Key Performance Indicators")
        
        detected_domain = KPICalculator.detect_domain(filtered_df)
        st.markdown(f"🔍 **Auto-detected Business Domain:** `{detected_domain.upper()}`")
        
        # Allow domain override
        domain_choice = st.selectbox("Force Domain Mapping", ["Auto-Detect", "Sales / Retail", "SaaS / Subscription", "Operations / Inventory", "General / Numerical Columns"], index=0)
        
        forced_domain = None
        if domain_choice == "Sales / Retail":
            forced_domain = "sales"
        elif domain_choice == "SaaS / Subscription":
            forced_domain = "saas"
        elif domain_choice == "Operations / Inventory":
            forced_domain = "operations"
        elif domain_choice == "General / Numerical Columns":
            forced_domain = "general"
            
        domain_to_calculate = forced_domain or detected_domain
        
        # Expandable Custom column mapping to resolve mismatch
        with st.expander("🛠 Manual Column Mapping"):
            st.markdown("Map logically expected metric inputs to specific database columns if auto-detection is incorrect:")
            
            # Formulate selectors based on mapped domain
            if domain_to_calculate == 'sales':
                revenue_col_sel = st.selectbox("Revenue / Sales Amount Column", filtered_df.columns, index=0)
                order_col_sel = st.selectbox("Order / Transaction ID Column", ["None"] + filtered_df.columns.tolist(), index=0)
                qty_col_sel = st.selectbox("Quantity Sold Column", ["None"] + filtered_df.columns.tolist(), index=0)
                profit_col_sel = st.selectbox("Profit Column", ["None"] + filtered_df.columns.tolist(), index=0)
                
                custom_maps = {}
                custom_maps['revenue'] = revenue_col_sel
                if order_col_sel != "None": custom_maps['order_id'] = order_col_sel
                if qty_col_sel != "None": custom_maps['quantity'] = qty_col_sel
                if profit_col_sel != "None": custom_maps['profit'] = profit_col_sel
                st.session_state.manual_kpi_mappings = custom_maps
                
            elif domain_to_calculate == 'saas':
                cust_col_sel = st.selectbox("Unique Customer ID Column", filtered_df.columns, index=0)
                churn_col_sel = st.selectbox("Churn / Canceled Indicator Column", ["None"] + filtered_df.columns.tolist(), index=0)
                mrr_col_sel = st.selectbox("Subscription Price / MRR Column", ["None"] + filtered_df.columns.tolist(), index=0)
                
                custom_maps = {}
                custom_maps['customer_id'] = cust_col_sel
                if churn_col_sel != "None": custom_maps['churn'] = churn_col_sel
                if mrr_col_sel != "None": custom_maps['mrr'] = mrr_col_sel
                st.session_state.manual_kpi_mappings = custom_maps
                
            elif domain_to_calculate == 'operations':
                sku_col_sel = st.selectbox("SKU / Product ID Column", filtered_df.columns, index=0)
                stock_col_sel = st.selectbox("Quantity On Hand / Stock Level Column", ["None"] + filtered_df.columns.tolist(), index=0)
                cost_col_sel = st.selectbox("Unit Cost / Valuation Column", ["None"] + filtered_df.columns.tolist(), index=0)
                lead_col_sel = st.selectbox("Supply Lead Time Column", ["None"] + filtered_df.columns.tolist(), index=0)
                
                custom_maps = {}
                custom_maps['sku'] = sku_col_sel
                if stock_col_sel != "None": custom_maps['stock'] = stock_col_sel
                if cost_col_sel != "None": custom_maps['cost'] = cost_col_sel
                if lead_col_sel != "None": custom_maps['lead_time'] = lead_col_sel
                st.session_state.manual_kpi_mappings = custom_maps
            else:
                st.info("No custom overrides needed for General domain.")
                
        # Calculate KPIs
        kpi_results = KPICalculator.calculate_kpis(
            filtered_df, 
            domain=domain_to_calculate, 
            custom_mappings=st.session_state.manual_kpi_mappings
        )
        
        # Display KPIs in grid card layout
        st.markdown("##### Performance Scorecard")
        kpi_keys = list(kpi_results.keys())
        # Chunk into rows of 3
        for i in range(0, len(kpi_keys), 3):
            cols = st.columns(3)
            for j in range(3):
                if i + j < len(kpi_keys):
                    key = kpi_keys[i+j]
                    info = kpi_results[key]
                    val_str = info.get('format', str(info.get('value', '')))
                    desc = info.get('desc', '')
                    col_used = info.get('column', 'N/A')
                    
                    with cols[j]:
                        st.markdown(
                            f"""
                            <div class="metric-card">
                                <div class="metric-title">{key}</div>
                                <div class="metric-value">{val_str}</div>
                                <div class="metric-desc">{desc}</div>
                                <div style="font-size:10px; color:#475569; margin-top:8px;">Database source: <code>{col_used}</code></div>
                            </div>
                            """, 
                            unsafe_allow_html=True
                        )
                        
    # -------------------------------------------------------------
    # TAB 4: AI ANALYTICAL CHAT (NLQ)
    # -------------------------------------------------------------
    with tab4:
        st.markdown("### 💬 AI Data Analyst Assistant")
        st.caption("Ask questions about your data (e.g. 'Show me the top 5 product categories by revenue', 'Plot a histogram of prices', 'Are there missing values?').")
        
        # Configure API key warning
        if not api_key_input:
            st.warning("⚠️ **Demo Mode Active**: Enter a Google Gemini API Key in the sidebar to allow advanced conversational reasoning and dynamic chart drafting.")
            
        # Initialize agent
        agent = InsightGeneratorAgent(api_key=api_key_input)
        
        # Render chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg['role']):
                st.markdown(msg['content'])
                if 'dataframe' in msg and msg['dataframe'] is not None:
                    st.dataframe(msg['dataframe'])
                if 'figure' in msg and msg['figure'] is not None:
                    st.plotly_chart(msg['figure'], use_container_width=True)
                if 'stdout' in msg and msg['stdout'].strip():
                    st.code(msg['stdout'], language="text")
                if 'error' in msg and msg['error']:
                    st.error(f"Console Error: {msg['error']}")
                    
        # User input query
        user_query = st.chat_input("Ask a question about the dataset:")
        if user_query:
            # Show user message
            with st.chat_message("user"):
                st.markdown(user_query)
            st.session_state.chat_history.append({'role': 'user', 'content': user_query})
            
            # Response step
            with st.chat_message("assistant"):
                with st.spinner("Analyzing dataset & writing query code..."):
                    res = agent.generate_nlq_response(user_query, filtered_df)
                    
                    st.markdown(res['explanation'])
                    
                    if res['dataframe'] is not None:
                        st.dataframe(res['dataframe'])
                        
                    if res['figure'] is not None:
                        st.plotly_chart(res['figure'], use_container_width=True)
                        
                    if res['stdout'] and res['stdout'].strip():
                        st.code(res['stdout'], language="text")
                        
                    if res['error']:
                        st.error(f"Query Error: {res['error']}")
                        st.caption("Code executed:")
                        st.code(res['code'], language="python")
                        
            # Store in chat history
            st.session_state.chat_history.append({
                'role': 'assistant',
                'content': res['explanation'],
                'dataframe': res['dataframe'],
                'figure': res['figure'],
                'stdout': res['stdout'],
                'error': res['error'],
                'code': res['code']
            })

    # -------------------------------------------------------------
    # TAB 5: TIME SERIES FORECASTING
    # -------------------------------------------------------------
    with tab5:
        st.markdown("### 🔮 Time-Series Forecasting Engine")
        
        # Scans for dates and metrics
        date_cols, num_cols = ForecastAgent.detect_time_series_columns(filtered_df)
        
        if not date_cols:
            st.warning("⚠️ No valid date/time column detected in the dataset. Forecasting requires at least one temporal index.")
        elif not num_cols:
            st.warning("⚠️ No numerical columns available to project.")
        else:
            fc_cols = st.columns([1, 3])
            
            with fc_cols[0]:
                st.markdown("##### Model Parameters")
                selected_date = st.selectbox("Date Axis Variable", date_cols)
                selected_target = st.selectbox("Target Projection Metric", num_cols)
                
                selected_freq = st.selectbox("Aggregation Frequency", [
                    "Daily", "Weekly", "Monthly"
                ], index=2) # Default Monthly
                
                freq_val = 'D'
                if selected_freq == "Weekly": freq_val = 'W'
                elif selected_freq == "Monthly": freq_val = 'M'
                
                selected_agg = st.selectbox("Aggregation Function", ["sum", "mean"])
                
                horizon_periods = st.slider("Forecast Horizon (periods forward)", 3, 36, 12)
                
            with fc_cols[1]:
                st.markdown("##### Projection Chart")
                try:
                    full_fc_df, metrics, fc_fig = ForecastAgent.generate_forecast(
                        filtered_df,
                        selected_date,
                        selected_target,
                        frequency=freq_val,
                        horizon=horizon_periods,
                        agg_func=selected_agg
                    )
                    
                    st.plotly_chart(fc_fig, use_container_width=True)
                    
                    # Display metrics
                    m_cols = st.columns(3)
                    m_cols[0].metric("Residual MAE", f"{metrics['mae']:.2f}")
                    m_cols[1].metric("Residual RMSE", f"{metrics['rmse']:.2f}")
                    m_cols[2].metric("Observed Intervals", f"{metrics['n_obs']}")
                    
                    st.caption("Forecast model: Holt-Winters Exponential Smoothing. Shadowed area indicates the 95% confidence interval.")
                except Exception as e:
                    st.error(f"Forecasting model error: {str(e)}")
                    st.info("Ensure the date variable represents sequential timespans and contains enough entries relative to the grouping interval.")

    # -------------------------------------------------------------
    # TAB 6: STRATEGIC RECOMMENDATIONS
    # -------------------------------------------------------------
    with tab6:
        st.markdown("### 💡 AI-Driven Strategic Action Items")
        
        # Warnings and KPIs compilation for Recommendations context
        warnings_list = DataProfilingAgent.get_data_quality_warnings(filtered_df)
        kpi_results = KPICalculator.calculate_kpis(
            filtered_df, 
            domain=domain_to_calculate, 
            custom_mappings=st.session_state.manual_kpi_mappings
        )
        
        if not api_key_input:
            st.info("ℹ️ **Viewing Standard Guidelines**: Input a Google Gemini API Key in the sidebar to generate custom, context-specific recommendations tailored precisely to your metrics.")
            
        rec_engine = RecommendationEngine(api_key=api_key_input)
        
        with st.spinner("Compiling consulting brief..."):
            recommendations = rec_engine.generate_recommendations(
                filtered_df,
                kpis=kpi_results,
                warnings=warnings_list,
                domain=domain_to_calculate
            )
            
        # Display recommendations in 2x2 grid
        r_cols = st.columns(2)
        for idx, rec in enumerate(recommendations):
            col_idx = idx % 2
            
            # Badge styles
            impact = rec.get('impact', 'Medium')
            impact_badge = f'<span class="badge badge-high">High Impact</span>' if impact == 'High' else (
                f'<span class="badge badge-med">Medium Impact</span>' if impact == 'Medium' else f'<span class="badge badge-low">Low Impact</span>'
            )
            
            ease = rec.get('ease', 'Medium')
            ease_badge = f'<span class="badge badge-easy">{ease} to Do</span>'
            
            # Style border-color based on index domain
            border_color = "#6366F1" if idx == 0 else ("#3B82F6" if idx == 1 else ("#F43F5E" if idx == 2 else "#10B981"))
            
            with r_cols[col_idx]:
                st.markdown(
                    f"""
                    <div class="rec-card" style="border-left-color: {border_color};">
                        <div style="margin-bottom:10px;">
                            {impact_badge}
                            {ease_badge}
                            <span class="badge" style="background:rgba(255,255,255,0.05); color:#94A3B8;">{rec.get('domain', 'General')}</span>
                        </div>
                        <h4 style="margin: 0 0 10px 0; color:#FFFFFF; font-weight:700; font-size:18px;">{rec.get('title', 'Recommendation')}</h4>
                        <p style="font-size:13.5px; color:#CBD5E1; line-height:1.5; margin-bottom:15px;">{rec.get('description', '')}</p>
                        <div style="background:rgba(99, 102, 241, 0.08); border: 1px solid rgba(99, 102, 241, 0.2); border-radius:8px; padding:10px 14px; font-size:12.5px; color:#F1F5F9;">
                            <b>Immediate Action:</b> {rec.get('action_step', '')}
                        </div>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )

    # -------------------------------------------------------------
    # TAB 7: REPORT CENTER
    # -------------------------------------------------------------
    with tab7:
        st.markdown("### 📥 Report Export & Downloads")
        st.write("Generate a printable PDF summary report of all metric scorecards, data anomalies, and strategic recommendations.")
        
        # Build report elements
        warnings_list = DataProfilingAgent.get_data_quality_warnings(filtered_df)
        kpi_results = KPICalculator.calculate_kpis(
            filtered_df, 
            domain=domain_to_calculate, 
            custom_mappings=st.session_state.manual_kpi_mappings
        )
        rec_engine = RecommendationEngine(api_key=api_key_input)
        recs = rec_engine.generate_recommendations(
            filtered_df,
            kpis=kpi_results,
            warnings=warnings_list,
            domain=domain_to_calculate
        )
        
        # Get executive summary using InsightGenerator
        insight_agent = InsightGeneratorAgent(api_key=api_key_input)
        
        with st.spinner("Assembling executive narrative..."):
            summary_markdown = insight_agent.generate_dataset_summary_insights(
                filtered_df,
                kpis=kpi_results,
                warnings=warnings_list
            )
            
        st.markdown("##### Executive Summary Preview")
        st.info(summary_markdown)
        
        # Build PDF Button
        try:
            pdf_bytes = PDFReportGenerator.build_pdf(
                filtered_df,
                kpi_results,
                warnings_list,
                recs,
                domain=domain_to_calculate,
                executive_summary=summary_markdown
            )
            
            st.download_button(
                label="📥 Download Executive PDF Report",
                data=pdf_bytes,
                file_name="executive_business_report.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"Error compiling PDF: {str(e)}")
            
        st.markdown("##### Data Exporter")
        export_col1, export_col2 = st.columns(2)
        
        with export_col1:
            csv_data = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Cleaned Dataset (CSV)",
                data=csv_data,
                file_name="cleaned_business_dataset.csv",
                mime="text/csv",
                use_container_width=True
            )
            
        with export_col2:
            # Excel export using openpyxl
            towrite = BytesIO()
            with pd.ExcelWriter(towrite, engine='openpyxl') as writer:
                filtered_df.to_excel(writer, index=False, sheet_name='Cleaned Data')
            excel_data = towrite.getvalue()
            st.download_button(
                label="📥 Export Cleaned Dataset (Excel)",
                data=excel_data,
                file_name="cleaned_business_dataset.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
