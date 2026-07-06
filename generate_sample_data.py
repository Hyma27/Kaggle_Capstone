import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Seed for reproducibility
np.random.seed(42)

# Generate 500 records
num_records = 500

categories = ['Electronics', 'Clothing', 'Home & Kitchen', 'Books', 'Sports']
products = {
    'Electronics': ['Laptop', 'Smartphone', 'Headphones', 'Smartwatch', 'Tablet'],
    'Clothing': ['T-Shirt', 'Jeans', 'Jacket', 'Sneakers', 'Socks'],
    'Home & Kitchen': ['Blender', 'Coffee Maker', 'Air Fryer', 'Cookware Set', 'Toaster'],
    'Books': ['Fiction Novel', 'Biography', 'Sci-Fi Trilogy', 'Self-Help Book', 'History Book'],
    'Sports': ['Yoga Mat', 'Dumbbells', 'Running Shoes', 'Water Bottle', 'Gym Bag']
}
unit_prices = {
    'Laptop': 999.99, 'Smartphone': 699.99, 'Headphones': 99.99, 'Smartwatch': 199.99, 'Tablet': 349.99,
    'T-Shirt': 19.99, 'Jeans': 49.99, 'Jacket': 89.99, 'Sneakers': 79.99, 'Socks': 9.99,
    'Blender': 39.99, 'Coffee Maker': 59.99, 'Air Fryer': 120.00, 'Cookware Set': 149.99, 'Toaster': 29.99,
    'Fiction Novel': 14.99, 'Biography': 24.99, 'Sci-Fi Trilogy': 29.99, 'Self-Help Book': 19.99, 'History Book': 21.99,
    'Yoga Mat': 25.00, 'Dumbbells': 45.00, 'Running Shoes': 85.00, 'Water Bottle': 15.00, 'Gym Bag': 35.00
}

# Generate dates over the last 365 days
start_date = datetime(2025, 7, 1)
date_list = [start_date + timedelta(days=int(np.random.randint(0, 365))) for _ in range(num_records)]

data = []
for i in range(num_records):
    category = np.random.choice(categories)
    product = np.random.choice(products[category])
    qty = int(np.random.randint(1, 6))
    price = unit_prices[product]
    
    # Intentionally format some values as strings with currency symbols to test the data cleaning agent
    if i % 10 == 0:
        price_str = f"${price:,.2f}"
    else:
        price_str = price
        
    revenue = qty * price
    profit = revenue * np.random.uniform(0.15, 0.45) # 15% to 45% profit margin
    
    # Introduce some duplicates
    order_id = f"ORD-{10000 + (i if i % 45 != 0 else i - 1)}"
    
    # Customer Info
    cust_id = f"CUST-{1000 + np.random.randint(1, 150)}"
    
    # Inactive/Churn indicators for SaaS domain tests (15% churn rate)
    churn = 1 if np.random.rand() < 0.15 else 0
    
    # Inventory attributes
    stock_level = int(np.random.randint(0, 120))
    if stock_level < 15: # Intentionally force some out-of-stocks
        stock_level = 0
        
    lead_time = int(np.random.randint(1, 15))
    
    # Introduce random missing values in 'Profit' (around 5% nulls)
    profit_val = profit if np.random.rand() > 0.05 else np.nan
    
    data.append({
        'Order ID': order_id,
        'Order Date': date_list[i].strftime('%Y-%m-%d'),
        'Customer ID': cust_id,
        'Category': category,
        'Product': product,
        'Quantity': qty,
        'Price': price_str,
        'Revenue': revenue,
        'Profit': profit_val,
        'Churn': churn,
        'Stock Level': stock_level,
        'Lead Time': lead_time
    })

df = pd.DataFrame(data)

# Add exact duplicate rows (around 5 duplicate records)
duplicates = df.sample(5)
df = pd.concat([df, duplicates], ignore_index=True)

# Save to CSV
df.to_csv('sample_sales_data.csv', index=False)
print("Generated sample_sales_data.csv with 505 rows (5 duplicates).")
