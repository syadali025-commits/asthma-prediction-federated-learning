import pandas as pd
import numpy as np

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
print("FEDERATED CLIENT CREATION")
print("=" * 60)

# ==========================================
# SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop("Asthma", axis=1)
y = df["Asthma"]

print("Total features:", X.shape[1])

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

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# STANDARDIZATION
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# CREATE 3 CLIENTS
# ==========================================

X_clients = np.array_split(X_train_scaled, 3)
y_clients = np.array_split(y_train.to_numpy(), 3)

# ==========================================
# DISPLAY CLIENT INFORMATION
# ==========================================

print("\n" + "=" * 60)
print("CLIENT INFORMATION")
print("=" * 60)

for i in range(3):

    print("\nClient", i + 1)

    print("Number of samples:", len(X_clients[i]))

    print("Number of features:", X_clients[i].shape[1])

    unique, counts = np.unique(
        y_clients[i],
        return_counts=True
    )

    print("Class distribution:")

    for label, count in zip(unique, counts):
        print("  Asthma =", label, ":", count)

print("\n" + "=" * 60)
print("CLIENT CREATION COMPLETED")
print("=" * 60)