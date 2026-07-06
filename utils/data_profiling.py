import pandas as pd
import numpy as np

class DataProfilingAgent:
    @staticmethod
    def get_dataset_overview(df: pd.DataFrame):
        """
        Returns high-level statistics of the dataset.
        """
        num_rows, num_cols = df.shape
        total_cells = num_rows * num_cols
        total_missing = df.isnull().sum().sum()
        pct_missing = (total_missing / total_cells * 100) if total_cells > 0 else 0
        
        try:
            memory_usage = df.memory_usage(deep=True).sum()
            # Convert to human readable string
            if memory_usage < 1024:
                mem_str = f"{memory_usage} B"
            elif memory_usage < 1024 * 1024:
                mem_str = f"{memory_usage / 1024:.2f} KB"
            else:
                mem_str = f"{memory_usage / (1024 * 1024):.2f} MB"
        except Exception:
            mem_str = "Unknown"
            
        duplicate_rows = df.duplicated().sum()
        
        return {
            "num_rows": num_rows,
            "num_cols": num_cols,
            "total_cells": total_cells,
            "total_missing": total_missing,
            "pct_missing": pct_missing,
            "memory_usage": mem_str,
            "duplicate_rows": duplicate_rows
        }

    @staticmethod
    def get_column_profiles(df: pd.DataFrame):
        """
        Returns detailed summary statistics for every column in the dataset.
        """
        profiles = []
        for col in df.columns:
            series = df[col]
            dtype = str(series.dtype)
            total = len(series)
            null_count = series.isnull().sum()
            null_pct = (null_count / total * 100) if total > 0 else 0
            distinct_count = series.nunique(dropna=True)
            distinct_pct = (distinct_count / total * 100) if total > 0 else 0
            
            profile = {
                "column": col,
                "dtype": dtype,
                "null_count": null_count,
                "null_pct": null_pct,
                "distinct_count": distinct_count,
                "distinct_pct": distinct_pct
            }
            
            # Numeric stats
            if pd.api.types.is_numeric_dtype(series):
                desc = series.describe()
                profile.update({
                    "type": "numeric",
                    "mean": desc.get("mean", np.nan),
                    "std": desc.get("std", np.nan),
                    "min": desc.get("min", np.nan),
                    "q25": desc.get("25%", np.nan),
                    "median": desc.get("50%", np.nan),
                    "q75": desc.get("75%", np.nan),
                    "max": desc.get("max", np.nan),
                    "skew": series.skew() if len(series.dropna()) > 2 else np.nan
                })
            # Datetime stats
            elif pd.api.types.is_datetime64_any_dtype(series):
                profile.update({
                    "type": "datetime",
                    "min": str(series.min()) if not series.isnull().all() else "NaT",
                    "max": str(series.max()) if not series.isnull().all() else "NaT",
                })
            # Categorical stats
            elif isinstance(series.dtype, pd.CategoricalDtype) or series.dtype == 'object':
                top_val = series.mode().iloc[0] if not series.mode().empty else np.nan
                freq = series.value_counts().iloc[0] if distinct_count > 0 else np.nan
                profile.update({
                    "type": "categorical" if isinstance(series.dtype, pd.CategoricalDtype) else "text",
                    "top": top_val,
                    "freq": freq
                })
            else:
                profile.update({
                    "type": "other"
                })
                
            profiles.append(profile)
            
        return pd.DataFrame(profiles)

    @staticmethod
    def get_data_quality_warnings(df: pd.DataFrame):
        """
        Generates warnings indicating data cleaning or structure issues.
        """
        warnings = []
        num_rows = len(df)
        
        for col in df.columns:
            series = df[col]
            
            # High missingness
            null_pct = (series.isnull().sum() / num_rows * 100) if num_rows > 0 else 0
            if null_pct > 30:
                warnings.append({
                    "column": col,
                    "type": "High Missingness",
                    "message": f"Column '{col}' has {null_pct:.1f}% missing values.",
                    "severity": "High" if null_pct > 50 else "Medium"
                })
                
            # Constant value
            distinct = series.nunique(dropna=True)
            if distinct == 1:
                warnings.append({
                    "column": col,
                    "type": "Constant Column",
                    "message": f"Column '{col}' has only one unique value: '{series.dropna().iloc[0]}'. It provides no information.",
                    "severity": "High"
                })
                
            # High Cardinality Text used as Categorical
            if pd.api.types.is_string_dtype(series) and not isinstance(series.dtype, pd.CategoricalDtype):
                if 20 < distinct < num_rows and (distinct / num_rows * 100) > 20:
                    warnings.append({
                        "column": col,
                        "type": "High Cardinality Text",
                        "message": f"Column '{col}' has high cardinality text ({distinct} unique values). Review if it's an ID or free-form text.",
                        "severity": "Low"
                    })
                    
            # Numeric anomalies
            if pd.api.types.is_numeric_dtype(series):
                # Skewness
                skew = series.skew()
                if not pd.isna(skew) and abs(skew) > 2.0:
                    warnings.append({
                        "column": col,
                        "type": "High Skewness",
                        "message": f"Column '{col}' is highly skewed (skewness = {skew:.2f}). Consider a logarithmic transform or review outliers.",
                        "severity": "Medium"
                    })
                    
                # Outliers detection via IQR
                q25 = series.quantile(0.25)
                q75 = series.quantile(0.75)
                iqr = q75 - q25
                if iqr > 0:
                    lower = q25 - 1.5 * iqr
                    upper = q75 + 1.5 * iqr
                    outliers = ((series < lower) | (series > upper)).sum()
                    if outliers > 0:
                        warnings.append({
                            "column": col,
                            "type": "Outliers Detected",
                            "message": f"Column '{col}' has {outliers} outlier records outside range [{lower:.2f}, {upper:.2f}] (IQR threshold).",
                            "severity": "Medium"
                        })
                        
        # Global dataset level checks
        duplicate_rows = df.duplicated().sum()
        if duplicate_rows > 0:
            warnings.append({
                "column": "Global",
                "type": "Duplicate Rows",
                "message": f"The dataset contains {duplicate_rows} exact duplicate rows. Consider removing them.",
                "severity": "Medium"
            })
            
        return warnings

    @staticmethod
    def get_correlation_matrix(df: pd.DataFrame):
        """
        Computes the correlation matrix for all numerical columns.
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return None
        return df[numeric_cols].corr()
