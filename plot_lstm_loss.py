import pandas as pd
import matplotlib.pyplot as plt
import json
import seaborn as sns

sns.set_style("darkgrid")

try:
    # Load the history data
    with open('lstm_history.json', 'r') as f:
        history = json.load(f)

    # Create a DataFrame from the history
    history_df = pd.DataFrame(history)
    history_df['Epoch'] = history_df.index + 1

    # Plot the training loss
    plt.figure(figsize=(10, 6))
    plt.plot(history_df['Epoch'], history_df['loss'], label='Training Loss', color='green', marker='o', markersize=2, linestyle='-')
    
    # Find the epoch with the minimum loss
    min_loss_epoch = history_df['loss'].idxmin()
    min_loss = history_df['loss'].min()
    plt.axvline(x=min_loss_epoch + 1, color='red', linestyle='--', label=f'Best Epoch ({min_loss_epoch + 1})')
    
    plt.title('LSTM Model Training Loss', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Mean Squared Error (MSE) Loss', fontsize=12)
    plt.legend(fontsize=10)
    plt.tight_layout()

    # Save the plot
    plt.savefig('lstm_loss_plot.png')
    print("LSTM loss plot saved as 'lstm_loss_plot.png'")

except FileNotFoundError:
    print("Error: 'lstm_history.json' not found.")
    print("Please run 'run_lstm_and_save_data.py' first to generate the data.")
except Exception as e:
    print(f"An error occurred: {e}")