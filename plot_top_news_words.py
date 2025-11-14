import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

try:
    # Load news data
    news_data = pd.read_csv("news_data.csv")
    
    # Combine all news columns into a single list of headlines
    # Melt the dataframe to long format
    news_long = news_data.melt(id_vars=['Date'], value_name='Headline')
    
    # Drop any missing headlines
    news_long = news_long.dropna(subset=['Headline'])
    
    # --- Text Processing ---
    
    # Use CountVectorizer to get word counts
    # stop_words='english' automatically removes common English stop words
    # max_features=30 gets the top 30 most frequent words
    vectorizer = CountVectorizer(stop_words='english', max_features=30)
    
    # Fit and transform the headlines
    word_counts = vectorizer.fit_transform(news_long['Headline'])
    
    # Sum word counts across all documents
    sum_words = word_counts.sum(axis=0) 
    
    # Get the word-frequency pairs
    words_freq = [(word, sum_words[0, idx]) for word, idx in vectorizer.vocabulary_.items()]
    
    # Sort by frequency
    words_freq = sorted(words_freq, key = lambda x: x[1], reverse=True)
    
    # Create a DataFrame for plotting
    top_words_df = pd.DataFrame(words_freq, columns = ['Word', 'Frequency'])
    
    # --- Plotting ---
    plt.figure(figsize=(12, 8))
    sns.barplot(
        data=top_words_df, 
        x='Frequency', 
        y='Word', 
        palette='rocket'
    )
    
    plt.title('Top 30 Most Frequent Words in News Headlines', fontsize=16)
    plt.xlabel('Frequency (Count)', fontsize=12)
    plt.ylabel('Word', fontsize=12)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('top_news_words_barchart.png')
    print("Top news words bar chart saved as 'top_news_words_barchart.png'")

except FileNotFoundError:
    print("Error: 'news_data (1).csv' not found.")
except ImportError:
    print("Error: 'sklearn' library not found. This script requires it.")
except Exception as e:
    print(f"An error occurred: {e}")