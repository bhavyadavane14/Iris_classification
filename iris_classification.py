# Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load Dataset

iris = load_iris()

# Convert into DataFrame

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add Target Column

df['species'] = iris.target

# Display Dataset

print("First 5 Records")
print(df.head())

# Dataset Information

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nData Types")
print(df.dtypes)

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe())

# Sepal Length Distribution

plt.figure(figsize=(8,5))
sns.histplot(df['sepal length (cm)'], kde=True)
plt.title("Sepal Length Distribution")
plt.show()

# Pair Plot

sns.pairplot(df, hue='species')
plt.title("Pair Plot of Iris Features")
plt.show()

# Correlation Matrix

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Matrix")
plt.show()