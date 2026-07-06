import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Premium color palette matching Slate Dark Theme
PRIMARY_COLOR = "#6366F1"  # Indigo
SECONDARY_COLOR = "#3B82F6"  # Blue
ACCENT_COLOR = "#F43F5E"  # Rose
GRID_COLOR = "rgba(255, 255, 255, 0.08)"
BG_COLOR = "rgba(11, 15, 25, 0.7)"
PAPER_COLOR = "rgba(30, 41, 59, 0.7)"
TEXT_COLOR = "#F8FAFC"

def apply_premium_layout(fig):
    """
    Applies the slate dark-theme design style to a Plotly figure.
    """
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif"),
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(
            gridcolor=GRID_COLOR,
            linecolor=GRID_COLOR,
            zeroline=False,
            title_font=dict(size=13, color="#94A3B8"),
            tickfont=dict(size=11, color="#64748B")
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            linecolor=GRID_COLOR,
            zeroline=False,
            title_font=dict(size=13, color="#94A3B8"),
            tickfont=dict(size=11, color="#64748B")
        ),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.6)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
            font=dict(size=11)
        ),
        hoverlabel=dict(
            bgcolor="#1E293B",
            font_size=12,
            font_family="Inter, sans-serif"
        )
    )
    return fig

class DashboardGenerator:
    @staticmethod
    def create_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, color_col: str = None, barmode: str = 'group'):
        """
        Generates a premium bar chart.
        """
        fig = px.bar(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            barmode=barmode,
            color_discrete_sequence=[PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_COLOR] + px.colors.qualitative.Safe,
            template="plotly_dark"
        )
        return apply_premium_layout(fig)

    @staticmethod
    def create_line_chart(df: pd.DataFrame, x_col: str, y_col: str, color_col: str = None, markers: bool = True):
        """
        Generates a premium line chart.
        """
        # Sort values by X to avoid zigzag lines in time series
        df_sorted = df.sort_values(by=x_col)
        fig = px.line(
            df_sorted,
            x=x_col,
            y=y_col,
            color=color_col,
            markers=markers,
            color_discrete_sequence=[PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_COLOR] + px.colors.qualitative.Safe,
            template="plotly_dark"
        )
        return apply_premium_layout(fig)

    @staticmethod
    def create_scatter_plot(df: pd.DataFrame, x_col: str, y_col: str, color_col: str = None, size_col: str = None):
        """
        Generates a premium scatter plot.
        """
        # Avoid negative values in size
        size_series = None
        if size_col:
            size_series = df[size_col].fillna(0)
            min_val = size_series.min()
            if min_val < 0:
                size_series = size_series - min_val
                
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            size=size_series,
            color_discrete_sequence=[PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_COLOR] + px.colors.qualitative.Safe,
            template="plotly_dark"
        )
        return apply_premium_layout(fig)

    @staticmethod
    def create_pie_chart(df: pd.DataFrame, names_col: str, values_col: str, max_slices: int = 8):
        """
        Generates a clean, modern pie chart with an 'Other' grouping for low frequency slices.
        """
        grouped = df.groupby(names_col)[values_col].sum().reset_index()
        grouped = grouped.sort_values(by=values_col, ascending=False)
        
        if len(grouped) > max_slices:
            top_slices = grouped.iloc[:max_slices - 1]
            other_val = grouped.iloc[max_slices - 1:][values_col].sum()
            other_df = pd.DataFrame([{names_col: 'Other / Remaining', values_col: other_val}])
            grouped = pd.concat([top_slices, other_df], ignore_index=True)
            
        fig = px.pie(
            grouped,
            names=names_col,
            values=values_col,
            hole=0.4, # Donut chart style
            color_discrete_sequence=[PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_COLOR] + px.colors.qualitative.Safe,
            template="plotly_dark"
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig = apply_premium_layout(fig)
        fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
        return fig

    @staticmethod
    def create_box_plot(df: pd.DataFrame, x_col: str, y_col: str, color_col: str = None):
        """
        Generates a premium box plot to show distributions across categories.
        """
        fig = px.box(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            color_discrete_sequence=[PRIMARY_COLOR, SECONDARY_COLOR, ACCENT_COLOR] + px.colors.qualitative.Safe,
            template="plotly_dark"
        )
        return apply_premium_layout(fig)

    @staticmethod
    def create_histogram(df: pd.DataFrame, col: str, bins: int = 30):
        """
        Generates a premium histogram to display value frequency distribution.
        """
        fig = px.histogram(
            df,
            x=col,
            nbins=bins,
            color_discrete_sequence=[PRIMARY_COLOR],
            template="plotly_dark"
        )
        fig.update_layout(bargap=0.05)
        return apply_premium_layout(fig)

    @staticmethod
    def create_correlation_heatmap(corr_df: pd.DataFrame):
        """
        Generates an interactive correlation heatmap.
        """
        if corr_df is None or corr_df.empty:
            return None
            
        fig = go.Figure(data=go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns,
            y=corr_df.index,
            colorscale='RdBu_r', # Red-Blue divergent scale (Standard for correlation)
            zmin=-1,
            zmax=1,
            text=np.round(corr_df.values, 2),
            texttemplate="%{text}",
            hoverongaps = False
        ))
        fig.update_layout(
            title="Numerical Features Correlation Heatmap",
            template="plotly_dark"
        )
        return apply_premium_layout(fig)
