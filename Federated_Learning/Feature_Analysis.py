import pandas as pd
import numpy as np

# ==========================================
# DATASET PATH
# ==========================================

dataset_path = r"C:\Users\syed ali\OneDrive\Documents\Desktop\Astma_Predction\Dataset\train_smote_tomek.csv"

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(dataset_path)

print("=" * 60)
print("FEATURE ANALYSIS")
print("=" * 60)

# Separate features and target
X = df.drop("Asthma", axis=1)
y = df["Asthma"]

# ==========================================
# CORRELATION WITH ASTHMA
# ==========================================

correlations = df.corr(numeric_only=True)["Asthma"].drop("Asthma")

# Sort by absolute correlation
correlations = correlations.abs().sort_values(ascending=False)

print("\nTop 30 features related to Asthma:")
print("=" * 60)

print(correlations.head(30))

correlations.head(30).to_csv(
    "top_asthma_features.csv",
    header=["Absolute_Correlation"]
)

print("\nTop features saved to:")
print("top_asthma_features.csv")