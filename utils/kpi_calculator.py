import pandas as pd
import numpy as np

class KPICalculator:
    @staticmethod
    def detect_domain(df: pd.DataFrame):
        """
        Auto-detects the business domain of a dataset by scanning column names.
        Returns: 'sales', 'saas', 'operations', or 'general'
        """
        cols = [c.lower() for c in df.columns]
        
        sales_keywords = {'sales', 'revenue', 'price', 'amount', 'cost', 'profit', 'margin', 'order_id', 'order', 'qty', 'quantity', 'transaction'}
        saas_keywords = {'churn', 'retention', 'subscription', 'subscriber', 'ltv', 'mrr', 'arr', 'active_users', 'signup', 'user_id', 'customer_id'}
        ops_keywords = {'sku', 'stock', 'inventory', 'warehouse', 'lead_time', 'reorder', 'supplier', 'delivery', 'on_hand', 'shipped'}
        
        sales_score = sum(1 for kw in sales_keywords if any(kw in c for c in cols))
        saas_score = sum(1 for kw in saas_keywords if any(kw in c for c in cols))
        ops_score = sum(1 for kw in ops_keywords if any(kw in c for c in cols))
        
        scores = {
            'sales': sales_score,
            'saas': saas_score,
            'operations': ops_score
        }
        
        max_domain = max(scores, key=scores.get)
        if scores[max_domain] >= 2:
            return max_domain
        return 'general'

    @classmethod
    def calculate_kpis(cls, df: pd.DataFrame, domain=None, custom_mappings=None):
        """
        Calculates domain-specific or general KPIs for a dataset.
        domain: forced domain override (optional)
        custom_mappings: dictionary mapping logical KPI inputs to actual columns
        """
        if domain is None:
            domain = cls.detect_domain(df)
            
        mappings = custom_mappings or {}
        cols = {c.lower(): c for c in df.columns}
        
        # Helper to find column matching keywords
        def find_col(keywords, fallback_default=None):
            for kw in keywords:
                if kw in mappings:
                    return mappings[kw]
                for c_low in cols:
                    if kw in c_low:
                        return cols[c_low]
            return fallback_default

        kpis = {}
        
        if domain == 'sales':
            rev_col = find_col(['revenue', 'sales', 'amount', 'price'])
            order_col = find_col(['order_id', 'order', 'transaction'])
            qty_col = find_col(['quantity', 'qty'])
            profit_col = find_col(['profit', 'margin', 'gain'])
            cost_col = find_col(['cost', 'expense'])
            
            # Revenue
            if rev_col and pd.api.types.is_numeric_dtype(df[rev_col]):
                total_rev = df[rev_col].sum()
                kpis['Total Revenue'] = {
                    'value': total_rev,
                    'format': f"${total_rev:,.2f}",
                    'desc': "Total sales generated during the period.",
                    'column': rev_col
                }
            else:
                total_rev = 0
                
            # Orders count
            if order_col:
                total_orders = df[order_col].nunique()
            else:
                total_orders = len(df)
            kpis['Total Orders'] = {
                'value': total_orders,
                'format': f"{total_orders:,}",
                'desc': "Total count of orders or transactions.",
                'column': order_col or 'Row Count'
            }
            
            # Average Order Value (AOV)
            if total_orders > 0 and total_rev > 0:
                aov = total_rev / total_orders
                kpis['Average Order Value (AOV)'] = {
                    'value': aov,
                    'format': f"${aov:,.2f}",
                    'desc': "Average amount spent per order transaction.",
                    'column': f"{rev_col} / {order_col or 'Rows'}"
                }
                
            # Profitability
            if profit_col and pd.api.types.is_numeric_dtype(df[profit_col]):
                total_profit = df[profit_col].sum()
                kpis['Total Profit'] = {
                    'value': total_profit,
                    'format': f"${total_profit:,.2f}",
                    'desc': "Net profit after cost deduction.",
                    'column': profit_col
                }
                if total_rev > 0:
                    margin = (total_profit / total_rev) * 100
                    kpis['Profit Margin'] = {
                        'value': margin,
                        'format': f"{margin:.2f}%",
                        'desc': "Profit margin relative to total revenue.",
                        'column': f"{profit_col} / {rev_col}"
                    }
            elif cost_col and pd.api.types.is_numeric_dtype(df[cost_col]) and total_rev > 0:
                total_cost = df[cost_col].sum()
                total_profit = total_rev - total_cost
                margin = (total_profit / total_rev) * 100
                kpis['Total Profit'] = {
                    'value': total_profit,
                    'format': f"${total_profit:,.2f}",
                    'desc': "Calculated as Revenue minus Cost.",
                    'column': f"{rev_col} - {cost_col}"
                }
                kpis['Profit Margin'] = {
                    'value': margin,
                    'format': f"{margin:.2f}%",
                    'desc': "Profit margin relative to total revenue.",
                    'column': f"Profit / {rev_col}"
                }
                
            # Quantity
            if qty_col and pd.api.types.is_numeric_dtype(df[qty_col]):
                total_qty = df[qty_col].sum()
                upt = total_qty / total_orders if total_orders > 0 else 0
                kpis['Total Units Sold'] = {
                    'value': total_qty,
                    'format': f"{total_qty:,}",
                    'desc': "Sum of product items sold.",
                    'column': qty_col
                }
                kpis['Units per Transaction (UPT)'] = {
                    'value': upt,
                    'format': f"{upt:.2f}",
                    'desc': "Average number of items in a single transaction.",
                    'column': f"{qty_col} / {order_col or 'Rows'}"
                }
                
        elif domain == 'saas':
            cust_col = find_col(['customer_id', 'user_id', 'subscriber_id', 'customer', 'user'])
            churn_col = find_col(['churn', 'cancelled', 'canceled', 'status', 'inactive'])
            mrr_col = find_col(['mrr', 'revenue', 'amount', 'monthly_spend'])
            active_col = find_col(['active', 'status'])
            
            # Total Customers
            if cust_col:
                total_custs = df[cust_col].nunique()
            else:
                total_custs = len(df)
            kpis['Total Customers'] = {
                'value': total_custs,
                'format': f"{total_custs:,}",
                'desc': "Count of unique subscribers or users.",
                'column': cust_col or 'Row Count'
            }
            
            # Monthly Recurring Revenue (MRR)
            if mrr_col and pd.api.types.is_numeric_dtype(df[mrr_col]):
                mrr_total = df[mrr_col].sum()
                kpis['Monthly Recurring Revenue (MRR)'] = {
                    'value': mrr_total,
                    'format': f"${mrr_total:,.2f}",
                    'desc': "Sum of all monthly subscription revenue.",
                    'column': mrr_col
                }
                arr_val = mrr_total * 12
                kpis['Annual Recurring Revenue (ARR)'] = {
                    'value': arr_val,
                    'format': f"${arr_val:,.2f}",
                    'desc': "Annualized recurring revenue prediction.",
                    'column': f"{mrr_col} * 12"
                }
                
                # Average Revenue Per User (ARPU)
                if total_custs > 0:
                    arpu = mrr_total / total_custs
                    kpis['Avg Revenue Per User (ARPU)'] = {
                        'value': arpu,
                        'format': f"${arpu:,.2f}",
                        'desc': "Average MRR contributed by each unique user.",
                        'column': f"{mrr_col} / Customers"
                    }
            else:
                mrr_total = 0
                
            # Churn Rate
            if churn_col:
                # If churn is boolean or 0/1 indicator
                if pd.api.types.is_numeric_dtype(df[churn_col]):
                    churn_count = df[churn_col].sum()
                else:
                    churn_count = df[churn_col].astype(str).str.lower().str.strip().isin(['yes', 'true', 'churned', 'inactive', '1']).sum()
                    
                churn_rate = (churn_count / len(df)) * 100
                kpis['Churn Rate'] = {
                    'value': churn_rate,
                    'format': f"{churn_rate:.2f}%",
                    'desc': "Percentage of lost customers in the dataset period.",
                    'column': churn_col
                }
                
                # LTV Estimation
                if mrr_total > 0 and churn_rate > 0:
                    arpu = mrr_total / total_custs if total_custs > 0 else 0
                    ltv = arpu / (churn_rate / 100)
                    kpis['Estimated Customer LTV'] = {
                        'value': ltv,
                        'format': f"${ltv:,.2f}",
                        'desc': "Estimated total revenue a customer yields over their lifespan.",
                        'column': "ARPU / Churn Rate"
                    }
                    
        elif domain == 'operations':
            sku_col = find_col(['sku', 'product_id', 'product', 'item'])
            stock_col = find_col(['stock', 'quantity_on_hand', 'on_hand', 'inventory', 'level'])
            cost_col = find_col(['cost', 'unit_cost', 'price'])
            lead_col = find_col(['lead_time', 'replenishment_time', 'delivery_time'])
            
            # Total SKUs
            if sku_col:
                total_skus = df[sku_col].nunique()
            else:
                total_skus = len(df)
            kpis['Total Unique SKUs'] = {
                'value': total_skus,
                'format': f"{total_skus:,}",
                'desc': "Total count of unique product variants (Stock Keeping Units).",
                'column': sku_col or 'Row Count'
            }
            
            # Total Stock Count
            if stock_col and pd.api.types.is_numeric_dtype(df[stock_col]):
                total_stock = df[stock_col].sum()
                kpis['Total Stock Count'] = {
                    'value': total_stock,
                    'format': f"{total_stock:,}",
                    'desc': "Total units of all products in stock.",
                    'column': stock_col
                }
                
                # Out of Stock Ratio
                oos_count = (df[stock_col] <= 0).sum()
                oos_pct = (oos_count / len(df)) * 100
                kpis['Out of Stock Rate'] = {
                    'value': oos_pct,
                    'format': f"{oos_pct:.2f}%",
                    'desc': "Percentage of products with zero or negative inventory levels.",
                    'column': stock_col
                }
                
                # Inventory Value
                if cost_col and pd.api.types.is_numeric_dtype(df[cost_col]):
                    val_stock = (df[stock_col] * df[cost_col]).sum()
                    kpis['Total Inventory Value'] = {
                        'value': val_stock,
                        'format': f"${val_stock:,.2f}",
                        'desc': "Monetary value of inventory evaluated at cost/price.",
                        'column': f"{stock_col} * {cost_col}"
                    }
            
            # Lead Time
            if lead_col and pd.api.types.is_numeric_dtype(df[lead_col]):
                avg_lead = df[lead_col].mean()
                kpis['Average Lead Time'] = {
                    'value': avg_lead,
                    'format': f"{avg_lead:.1f} days",
                    'desc': "Average time in days from order placement to stock receipt.",
                    'column': lead_col
                }
                
        # Fallback or General domain KPIs
        if not kpis or domain == 'general':
            # Identify numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols[:4]: # Limit to first 4 numerical columns
                col_sum = df[col].sum()
                col_mean = df[col].mean()
                
                kpis[f"Sum of {col}"] = {
                    'value': col_sum,
                    'format': f"{col_sum:,.2f}" if abs(col_sum) >= 0.01 else f"{col_sum}",
                    'desc': f"Total sum of values in '{col}'.",
                    'column': col
                }
                kpis[f"Average of {col}"] = {
                    'value': col_mean,
                    'format': f"{col_mean:,.2f}" if abs(col_mean) >= 0.01 else f"{col_mean}",
                    'desc': f"Mean average value of '{col}'.",
                    'column': col
                }
                
        # Generic record count
        kpis['Total Records'] = {
            'value': len(df),
            'format': f"{len(df):,}",
            'desc': "Total number of data entries analyzed.",
            'column': "Row Count"
        }
        
        return kpis
