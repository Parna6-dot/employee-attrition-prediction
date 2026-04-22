import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('data/WA_Fn-UseC_-HR-Employee-Attrition.csv')

print("Original shape:", df.shape)

# Drop columns that are useless for prediction
df = df.drop(['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours'], axis=1)

print("Shape after dropping useless columns:", df.shape)
print("\nRemaining columns:", df.columns.tolist())

# Convert Attrition column Yes/No to 1/0
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

# Convert OverTime column Yes/No to 1/0
df['OverTime'] = df['OverTime'].map({'Yes': 1, 'No': 0})

print("\nAttrition values after conversion:", df['Attrition'].unique())
print("OverTime values after conversion:", df['OverTime'].unique())

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

# Find all text columns
text_columns = df.select_dtypes(include=['object']).columns
print("\nText columns to encode:", text_columns.tolist())

# Convert each text column to numbers
for col in text_columns:
    df[col] = le.fit_transform(df[col])

print("All text columns converted successfully!")
print("\nData types after encoding:\n", df.dtypes)

# X = all columns except Attrition (these are our features/inputs)
X = df.drop('Attrition', axis=1)

# y = only Attrition column (this is what we want to predict)
y = df['Attrition']

print("\nFeatures shape (X):", X.shape)
print("Target shape (y):", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)
print("\nPhase 2 Complete! Data is ready for ML model!")