import pandas as pd
import numpy as np
import re

def auto_detect_types(df):
    """
    Analyzes columns in the dataframe and suggests data type conversions.
    Returns a dictionary of column name -> suggested type ('date', 'numeric', 'categorical', 'text')
    """
    suggestions = {}
    for col in df.columns:
        # If it's already numeric, suggest numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            suggestions[col] = 'numeric'
            continue
            
        # Try to sample non-null values
        non_nulls = df[col].dropna()
        if len(non_nulls) == 0:
            suggestions[col] = 'text'
            continue
            
        sample = non_nulls.head(100).astype(str)
        
        # Check for dates
        # Simple heuristic: see if we can parse at least 80% of samples as dates
        date_parse_success = 0
        for val in sample:
            # Avoid single integers or floats being parsed as dates
            if re.match(r'^\d+$', val) or re.match(r'^\d+\.\d+$', val):
                continue
            try:
                pd.to_datetime(val, errors='raise')
                date_parse_success += 1
            except (ValueError, TypeError, OverflowError):
                pass
        if date_parse_success / len(sample) > 0.8:
            suggestions[col] = 'date'
            continue
            
        # Check for currency or percentage numeric representations
        # e.g., $1,200.50 or 85.5%
        numeric_parse_success = 0
        for val in sample:
            cleaned_val = re.sub(r'[^\d\.\-\+]', '', val)
            try:
                float(cleaned_val)
                numeric_parse_success += 1
            except ValueError:
                pass
        if numeric_parse_success / len(sample) > 0.8:
            suggestions[col] = 'numeric'
            continue
            
        # Check for categorical: low cardinality
        unique_ratio = df[col].nunique() / len(df)
        if unique_ratio < 0.1 or df[col].nunique() < 20:
            suggestions[col] = 'categorical'
        else:
            suggestions[col] = 'text'
            
    return suggestions

def clean_currency_or_percentage(series):
    """
    Cleans currency characters ($ , £ €) and percentage signs (%) and parses to float.
    """
    def clean_val(val):
        if pd.isna(val):
            return np.nan
        val_str = str(val).strip()
        # Remove common currency symbols, commas, and percentage signs
        cleaned = re.sub(r'[^\d\.\-\+]', '', val_str)
        try:
            return float(cleaned)
        except ValueError:
            return np.nan
    return series.apply(clean_val)

class DataCleaningAgent:
    def __init__(self, df: pd.DataFrame):
        self.original_df = df.copy()
        self.current_df = df.copy()
        self.audit_log = [] # List of dicts describing changes

    def get_audit_summary(self):
        """Returns the log of changes made to the dataframe."""
        return self.audit_log

    def reset(self):
        """Resets the dataset to its original state."""
        self.current_df = self.original_df.copy()
        self.audit_log = []

    def remove_duplicates(self):
        """Removes duplicate rows."""
        before_count = len(self.current_df)
        self.current_df = self.current_df.drop_duplicates().reset_index(drop=True)
        after_count = len(self.current_df)
        diff = before_count - after_count
        if diff > 0:
            self.audit_log.append({
                "action": "Remove Duplicates",
                "details": f"Removed {diff} duplicate rows. Row count went from {before_count} to {after_count}.",
                "rows_affected": diff
            })
        return diff

    def handle_missing_values(self, column: str, strategy: str, constant_value=None):
        """
        Handles missing values in a column using a specific strategy:
        'drop_rows', 'mean', 'median', 'mode', 'constant', 'ffill', 'bfill'
        """
        if column not in self.current_df.columns:
            return
            
        null_count = self.current_df[column].isnull().sum()
        if null_count == 0:
            return
            
        before_df_len = len(self.current_df)
        
        if strategy == 'drop_rows':
            self.current_df = self.current_df.dropna(subset=[column]).reset_index(drop=True)
            after_df_len = len(self.current_df)
            rows_removed = before_df_len - after_df_len
            self.audit_log.append({
                "action": f"Drop Rows (Missing values in '{column}')",
                "details": f"Dropped {rows_removed} rows due to missing values in '{column}'.",
                "rows_affected": rows_removed
            })
        else:
            if strategy == 'mean':
                val = self.current_df[column].mean()
                fill_desc = f"mean value ({val:.2f})"
            elif strategy == 'median':
                val = self.current_df[column].median()
                fill_desc = f"median value ({val:.2f})"
            elif strategy == 'mode':
                mode_res = self.current_df[column].mode()
                val = mode_res.iloc[0] if not mode_res.empty else np.nan
                fill_desc = f"mode value ({val})"
            elif strategy == 'constant':
                val = constant_value
                fill_desc = f"constant value '{val}'"
            elif strategy == 'ffill':
                self.current_df[column] = self.current_df[column].ffill()
                self.audit_log.append({
                    "action": f"Forward Fill ('{column}')",
                    "details": f"Forward filled {null_count} missing values in '{column}'.",
                    "rows_affected": null_count
                })
                return
            elif strategy == 'bfill':
                self.current_df[column] = self.current_df[column].bfill()
                self.audit_log.append({
                    "action": f"Backward Fill ('{column}')",
                    "details": f"Backward filled {null_count} missing values in '{column}'.",
                    "rows_affected": null_count
                })
                return
            else:
                return
                
            self.current_df[column] = self.current_df[column].fillna(val)
            self.audit_log.append({
                "action": f"Impute Missing ('{column}')",
                "details": f"Filled {null_count} missing values in '{column}' using {fill_desc}.",
                "rows_affected": null_count
            })

    def convert_datatype(self, column: str, target_type: str):
        """
        Converts the datatype of a column: 'numeric', 'date', 'categorical', 'text'
        """
        if column not in self.current_df.columns:
            return
            
        old_type = str(self.current_df[column].dtype)
        
        try:
            if target_type == 'numeric':
                # First clean currency/percentage symbols if object type
                if self.current_df[column].dtype == 'object':
                    self.current_df[column] = clean_currency_or_percentage(self.current_df[column])
                else:
                    self.current_df[column] = pd.to_numeric(self.current_df[column], errors='coerce')
                new_type = str(self.current_df[column].dtype)
                
            elif target_type == 'date':
                self.current_df[column] = pd.to_datetime(self.current_df[column], errors='coerce')
                new_type = str(self.current_df[column].dtype)
                
            elif target_type == 'categorical':
                self.current_df[column] = self.current_df[column].astype('category')
                new_type = 'category'
                
            elif target_type == 'text':
                self.current_df[column] = self.current_df[column].astype(str)
                new_type = 'object'
                
            else:
                return
                
            self.audit_log.append({
                "action": f"Convert Datatype ('{column}')",
                "details": f"Converted '{column}' datatype from '{old_type}' to '{new_type}'.",
                "rows_affected": len(self.current_df)
            })
        except Exception as e:
            self.audit_log.append({
                "action": f"Convert Datatype Fail ('{column}')",
                "details": f"Failed to convert '{column}' to '{target_type}': {str(e)}",
                "rows_affected": 0
            })

    def handle_outliers(self, column: str, method='iqr', action='clip', threshold=1.5):
        """
        Handles outliers in a numerical column:
        method: 'iqr' or 'zscore'
        action: 'clip' (cap values to boundaries) or 'drop' (remove rows)
        """
        if column not in self.current_df.columns or not pd.api.types.is_numeric_dtype(self.current_df[column]):
            return
            
        series = self.current_df[column].dropna()
        if len(series) == 0:
            return
            
        if method == 'iqr':
            q25 = series.quantile(0.25)
            q75 = series.quantile(0.75)
            iqr = q75 - q25
            lower_bound = q25 - threshold * iqr
            upper_bound = q75 + threshold * iqr
        elif method == 'zscore':
            mean = series.mean()
            std = series.std()
            if std == 0:
                return
            lower_bound = mean - threshold * std
            upper_bound = mean + threshold * std
        else:
            return
            
        outliers_mask = (self.current_df[column] < lower_bound) | (self.current_df[column] > upper_bound)
        outlier_count = outliers_mask.sum()
        
        if outlier_count == 0:
            return
            
        if action == 'clip':
            self.current_df[column] = self.current_df[column].clip(lower=lower_bound, upper=upper_bound)
            self.audit_log.append({
                "action": f"Clip Outliers ('{column}')",
                "details": f"Clipped {outlier_count} outliers in '{column}' to range [{lower_bound:.2f}, {upper_bound:.2f}] using {method} (threshold={threshold}).",
                "rows_affected": outlier_count
            })
        elif action == 'drop':
            before_len = len(self.current_df)
            self.current_df = self.current_df[~outliers_mask].reset_index(drop=True)
            after_len = len(self.current_df)
            rows_removed = before_len - after_len
            self.audit_log.append({
                "action": f"Drop Outliers ('{column}')",
                "details": f"Dropped {rows_removed} rows containing outliers in '{column}' outside range [{lower_bound:.2f}, {upper_bound:.2f}] using {method} (threshold={threshold}).",
                "rows_affected": rows_removed
            })
