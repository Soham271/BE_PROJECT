import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

try:
    # Load stock data
    stock_data = pd.read_csv("stock_price.csv")
    
    # Select numerical columns for correlation
    numerical_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    
    # Calculate the correlation matrix
    corr_matrix = stock_data[numerical_cols].corr()
    
    # Plot the heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    
    plt.title('Stock Price Feature Correlation Heatmap', fontsize=16)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('stock_feature_heatmap.png')
    print("Stock feature heatmap saved as 'stock_feature_heatmap.png'")

except FileNotFoundError:
    print("Error: 'stock_price (1).csv' not found.")
except Exception as e:
    print(f"An error occurred: {e}")