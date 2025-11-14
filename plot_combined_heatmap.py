import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

try:
    # Load stock data
    stock_data = pd.read_csv("stock_price.csv")
    # Load sentiment data
    sentiment_data = pd.read_csv("sentiment.csv")
    
    # --- Data Preparation ---
    
    # 1. Stock Data
    # Convert stock 'Date' to datetime, then to just date (to match sentiment file)
    stock_data['Date'] = pd.to_datetime(stock_data['Date'], utc=True).dt.date
    # Calculate daily returns
    stock_data['Daily Return'] = stock_data['Close'].pct_change()
    # Select relevant stock columns
    stock_relevant = stock_data[['Date', 'Close', 'Volume', 'Daily Return']]
    
    # 2. Sentiment Data
    # Convert sentiment 'Date' to datetime, then to just date
    sentiment_data['Date'] = pd.to_datetime(sentiment_data['Date']).dt.date
    # Select relevant sentiment columns
    sentiment_relevant = sentiment_data[['Date', 'FinBERT score']]
    
    # 3. Merge Data
    # Merge on the common 'Date' column
    merged_df = pd.merge(stock_relevant, sentiment_relevant, on='Date', how='inner')
    
    # Drop any NaN rows (e.g., from the first day's pct_change)
    merged_df = merged_df.dropna()
    
    # --- Plotting ---
    
    # Calculate the correlation matrix of the merged data
    corr_matrix = merged_df[['Close', 'Volume', 'Daily Return', 'FinBERT score']].corr()
    
    # Plot the heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='viridis', fmt='.3f', linewidths=0.5)
    
    plt.title('Stock vs. Sentiment Correlation Heatmap', fontsize=16)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('combined_stock_sentiment_heatmap.png')
    print("Combined stock/sentiment heatmap saved as 'combined_stock_sentiment_heatmap.png'")

except FileNotFoundError:
    print("Error: 'stock_price (1).csv' or 'sentiment (1).csv' not found.")
except Exception as e:
    print(f"An error occurred: {e}")