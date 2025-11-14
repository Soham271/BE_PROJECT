import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_style("whitegrid")

# --- PLEASE UPDATE THESE VALUES ---
# Enter the final metrics printed from your 'run' scripts.
# I have filled in placeholder values.
# 'Accuracy' refers to your 'Pseudo-Accuracy (1 - MAPE)'
metrics_data = {
    'MLP': {
        'MAE': 253.4752,       # Example: 85.34
        'MAPE (%)': 2.06,   # Example: 0.0075 * 100
        'Accuracy (%)': 97.94 # Example: 0.9925 * 100
    },
    'LSTM': {
        'MAE': 190.26174926757812,       # Example: 60.12
        'MAPE (%)': 1.54,   # Example: 0.0052 * 100
        'Accuracy (%)': 98.46 # Example: 0.9948 * 100
    },
    'LSTM-BERT': {
        'MAE':  179.85784912109375,       # Example: 55.78
        'MAPE (%)':  1.46,   # Example: 0.0048 * 100
        'Accuracy (%)': 98.54# Example: 0.9952 * 100
    }
}
# ------------------------------------

# Convert the dictionary to a DataFrame
metrics_df = pd.DataFrame(metrics_data).T.reset_index()
metrics_df = metrics_df.rename(columns={'index': 'Model'})

# 'Melt' the DataFrame to long format for easy plotting with seaborn
df_melted = metrics_df.melt('Model', var_name='Metric', value_name='Value')

# Create the grouped bar plot
plt.figure(figsize=(14, 7))
g = sns.catplot(
    data=df_melted, kind="bar",
    x="Metric", y="Value", hue="Model",
    palette="viridis", height=6, aspect=2,
    sharey=False # Allow different y-axes
)

# Set titles and labels
g.ax.set_title('Model Performance Comparison', fontsize=16)
g.ax.set_ylabel('Metric Value')
g.ax.set_xlabel('Evaluation Metric')
g.despine(left=True)

# Add annotations to the bars
for ax in g.axes.flat:
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.2f}', 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='center', 
                    xytext=(0, 9), 
                    textcoords='offset points')

# Save the plot
plt.tight_layout()
plt.savefig('model_performance_comparison.png')
print("Model performance comparison plot saved as 'model_performance_comparison.png'")