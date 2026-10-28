import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================
# DATASET PATH
# ==========================================

dataset_path = r"C:\Users\syed ali\OneDrive\Documents\Desktop\Astma_Predction\Dataset\train_smote_tomek.csv"

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(dataset_path)

print("=" * 60)
print("DATASET")
print("=" * 60)

print("Shape:", df.shape)

# ==========================================
# SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop("Asthma", axis=1)
y = df["Asthma"]

print("\nNumber of features:", X.shape[1])
print("Target:", "Asthma")

# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

# ==========================================
# STANDARDIZATION
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\n" + "=" * 60)
print("STANDARDIZATION")
print("=" * 60)

print("Training data shape:", X_train_scaled.shape)
print("Testing data shape:", X_test_scaled.shape)

print("\nData preparation completed successfully!")