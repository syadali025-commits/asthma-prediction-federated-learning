import pandas as pd

dataset_path = r"C:\Users\syed ali\OneDrive\Documents\Desktop\Astma_Predction\Dataset\train_smote_tomek.csv"

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nAsthma Class Distribution:")
print(df["Asthma"].value_counts())

print("\nColumn Count:")
print(len(df.columns))