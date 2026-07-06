import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

class ForecastAgent:
    @staticmethod
    def detect_time_series_columns(df: pd.DataFrame):
        """
        Scans columns to identify potential Date/Time columns and Numerical Target columns.
        """
        date_cols = []
        numeric_cols = []
        
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                date_cols.append(col)
            elif df[col].dtype == 'object':
                # Try to check if parseable
                try:
                    # Sample some values
                    sample = df[col].dropna().head(10)
                    if len(sample) > 0:
                        pd.to_datetime(sample)
                        date_cols.append(col)
                except (ValueError, TypeError):
                    pass
            elif pd.api.types.is_numeric_dtype(df[col]):
                numeric_cols.append(col)
                
        return date_cols, numeric_cols

    @classmethod
    def generate_forecast(
        cls, 
        df: pd.DataFrame, 
        date_col: str, 
        target_col: str, 
        frequency: str = 'D', 
        horizon: int = 30,
        agg_func: str = 'sum'
    ):
        """
        Preprocesses dataframe into time series, fits a Holt-Winters or Simple Exponential Smoothing model,
        projects future values, computes progressive 95% confidence bands, and returns stats, data, and charts.
        
        frequency: 'D' (Daily), 'W' (Weekly), 'M' (Monthly)
        agg_func: 'sum' or 'mean'
        """
        # Create a working copy and ensure date is parsed
        ts_df = df[[date_col, target_col]].copy()
        ts_df[date_col] = pd.to_datetime(ts_df[date_col], errors='coerce')
        ts_df = ts_df.dropna(subset=[date_col, target_col])
        
        if len(ts_df) < 5:
            raise ValueError("Insufficient data points. A minimum of 5 records is required for forecasting.")
            
        # Group by date frequency
        if frequency == 'D':
            freq_str = 'D'
            freq_label = 'Daily'
        elif frequency == 'W':
            freq_str = 'W'
            freq_label = 'Weekly'
        elif frequency == 'M':
            freq_str = 'ME' # pandas month end
            freq_label = 'Monthly'
        else:
            freq_str = 'D'
            freq_label = 'Daily'
            
        ts_grouped = ts_df.groupby(pd.Grouper(key=date_col, freq=freq_str))[target_col]
        if agg_func == 'sum':
            ts_series = ts_grouped.sum()
        else:
            ts_series = ts_grouped.mean()
            
        # Ensure complete index with no gaps
        all_dates = pd.date_range(start=ts_series.index.min(), end=ts_series.index.max(), freq=freq_str)
        ts_series = ts_series.reindex(all_dates, fill_value=0.0)
        
        n_obs = len(ts_series)
        if n_obs < 3:
            raise ValueError(f"After grouping at {freq_label} frequency, there are only {n_obs} intervals. Choose a finer frequency or upload more data.")

        # Fit Holt-Winters or fallback to Simple Exponential Smoothing if data is short
        try:
            if n_obs >= 14:
                # Try seasonal
                # Business weeks have period 7, months have period 12
                seasonal_periods = 7 if frequency == 'D' else (4 if frequency == 'W' else 12)
                if n_obs < seasonal_periods * 2:
                    # Fallback to no seasonal, only trend
                    model = ExponentialSmoothing(
                        ts_series, 
                        trend='add', 
                        seasonal=None, 
                        initialization_method='estimated'
                    )
                else:
                    # Try additive seasonality
                    model = ExponentialSmoothing(
                        ts_series, 
                        trend='add', 
                        seasonal='add', 
                        seasonal_periods=seasonal_periods,
                        initialization_method='estimated'
                    )
            else:
                # Simple smoothing for short series
                model = ExponentialSmoothing(
                    ts_series, 
                    trend='add', 
                    seasonal=None,
                    initialization_method='estimated'
                )
            fitted_model = model.fit()
        except Exception:
            # Absolute fallback to Simple Exponential Smoothing with auto parameters
            model = ExponentialSmoothing(ts_series, trend=None, seasonal=None, initialization_method='estimated')
            fitted_model = model.fit()
            
        # Model evaluation metrics
        train_predictions = fitted_model.fittedvalues
        mae = mean_absolute_error(ts_series, train_predictions)
        rmse = root_mean_squared_error(ts_series, train_predictions)
        
        # Forecast future values
        forecast_index = pd.date_range(
            start=ts_series.index.max() + pd.tseries.frequencies.to_offset(freq_str),
            periods=horizon,
            freq=freq_str
        )
        forecast_values = fitted_model.forecast(steps=horizon)
        
        # Calculate standard deviation of residuals to compute confidence bands
        residuals = ts_series - train_predictions
        residual_std = residuals.std()
        
        # Calculate a progressive standard error for confidence bands
        # (uncertainty increases as we project further into the future)
        z_score = 1.96 # 95% Confidence Interval
        lower_bounds = []
        upper_bounds = []
        
        for i in range(1, horizon + 1):
            # Progressive uncertainty formula: error_std * sqrt(step)
            step_error = residual_std * np.sqrt(i)
            lower_bounds.append(max(0.0, forecast_values.iloc[i-1] - z_score * step_error)) # Bound below at 0
            upper_bounds.append(forecast_values.iloc[i-1] + z_score * step_error)
            
        # Combine into results dataframe
        history_df = pd.DataFrame({
            'Date': ts_series.index,
            'Value': ts_series.values,
            'Type': 'Historical',
            'Lower_CI': ts_series.values,
            'Upper_CI': ts_series.values
        })
        
        forecast_df = pd.DataFrame({
            'Date': forecast_index,
            'Value': forecast_values.values,
            'Type': 'Forecast',
            'Lower_CI': lower_bounds,
            'Upper_CI': upper_bounds
        })
        
        full_df = pd.concat([history_df, forecast_df], ignore_index=True)
        
        # Create Plotly graph
        fig = go.Figure()
        
        # Historical line
        fig.add_trace(go.Scatter(
            x=history_df['Date'],
            y=history_df['Value'],
            mode='lines+markers',
            name='Historical Data',
            line=dict(color='#6366F1', width=3),
            marker=dict(size=5)
        ))
        
        # Forecast line
        fig.add_trace(go.Scatter(
            x=forecast_df['Date'],
            y=forecast_df['Value'],
            mode='lines',
            name='Forecast Projection',
            line=dict(color='#F43F5E', width=3, dash='dash')
        ))
        
        # Confidence interval band (upper boundary)
        fig.add_trace(go.Scatter(
            x=forecast_df['Date'],
            y=forecast_df['Upper_CI'],
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            name='95% Upper CI'
        ))
        
        # Confidence interval band (lower boundary filled to upper)
        fig.add_trace(go.Scatter(
            x=forecast_df['Date'],
            y=forecast_df['Lower_CI'],
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(244, 63, 94, 0.15)',
            name='95% Confidence Interval'
        ))
        
        fig.update_layout(
            title=f"Time Series Forecast: {target_col} ({freq_label})",
            xaxis_title="Timeline",
            yaxis_title=target_col,
            hovermode="x unified",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC", family="Inter, sans-serif"),
            margin=dict(l=40, r=40, t=50, b=40),
            xaxis=dict(
                gridcolor="rgba(255, 255, 255, 0.08)",
                linecolor="rgba(255, 255, 255, 0.08)",
                zeroline=False
            ),
            yaxis=dict(
                gridcolor="rgba(255, 255, 255, 0.08)",
                linecolor="rgba(255, 255, 255, 0.08)",
                zeroline=False
            )
        )
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'n_obs': n_obs,
            'frequency': freq_label
        }
        
        return full_df, metrics, fig
