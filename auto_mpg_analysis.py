import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset
filepath = "auto-mpg.csv" 

# Load data
df = pd.read_csv(filepath)

# Data cleaning and preprocessing
if 'horsepower' in df.columns:
    df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')

df = df.dropna()

if 'origin' in df.columns:
    df['origin'] = df['origin'].map({1: 'USA', 2: 'Europe', 3: 'Japan'})

numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

print("Numeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# Histograms
if len(numeric_cols) > 0:
    df[numeric_cols].hist(bins=20, figsize=(15, 10), edgecolor='black')
    plt.suptitle('Histograms of Numeric Features', fontsize=16)
    plt.tight_layout()
    plt.savefig('histograms_auto_mpg.png')
    plt.show()

# Correlation heatmaps
if len(numeric_cols) > 1:
    plt.figure(figsize=(10, 8))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap (Numeric Features)', fontsize=14)
    plt.tight_layout()
    plt.savefig('correlation_auto_mpg.png')
    plt.show()

# Box plots
if len(numeric_cols) > 0:
    df[numeric_cols].plot(
        kind='box',
        subplots=True,
        layout=(len(numeric_cols)//3 + 1, 3),
        figsize=(15, 10),
        sharex=False,
        sharey=False
    )
    plt.suptitle('Box Plots of Numeric Features', fontsize=16)
    plt.tight_layout()
    plt.savefig('boxplots_auto_mpg.png')
    plt.show()

# Bar charts
for col in categorical_cols:
    # Skip 'car name' because it has too many unique values
    if col == 'car name':
        continue

    plt.figure(figsize=(8, 5))
    df[col].value_counts().plot(kind='bar', edgecolor='black')
    plt.title(f'{col} Distribution', fontsize=14)
    plt.xlabel(col)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'bar_{col}_auto_mpg.png')
    plt.show()

print("Visualisations saved as png files successfully!")
