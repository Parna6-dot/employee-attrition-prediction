import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('data/WA_Fn-UseC_-HR-Employee-Attrition.csv')

print("Dataset loaded successfully!")
print("Shape:", df.shape)  # rows and columns
# See first 5 rows
print(df.head())

# See all column names
print("\nColumns:", df.columns.tolist())

# See data types
print("\nData Types:\n", df.dtypes)
# Check missing values
print("\nMissing Values:\n", df.isnull().sum())
# Our target: Attrition (Yes = employee left, No = stayed)
print("\nAttrition Value Counts:\n", df['Attrition'].value_counts())

# Visualize it
sns.countplot(x='Attrition', data=df, palette='Set2')
plt.title('Employee Attrition Count')
plt.savefig('attrition_count.png')
plt.show()
# Age vs Attrition
plt.figure(figsize=(8,5))
sns.boxplot(x='Attrition', y='Age', data=df, palette='Set3')
plt.title('Age vs Attrition')
plt.savefig('age_vs_attrition.png')
plt.show()

# Department vs Attrition
plt.figure(figsize=(8,5))
sns.countplot(x='Department', hue='Attrition', data=df, palette='Set2')
plt.title('Department vs Attrition')
plt.savefig('dept_vs_attrition.png')
plt.show()

# Monthly Income vs Attrition
plt.figure(figsize=(8,5))
sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, palette='coolwarm')
plt.title('Monthly Income vs Attrition')
plt.savefig('income_vs_attrition.png')
plt.show()
 # Select only numeric columns
numeric_df = df.select_dtypes(include=[np.number])

plt.figure(figsize=(16,10))
sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('heatmap.png')
plt.show()
