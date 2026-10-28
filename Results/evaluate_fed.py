import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score, classification_report, precision_recall_curve, average_precision_score
from tensorflow import keras

BASE = r"C:\Users\syed ali\OneDrive\Documents\Desktop\Astma_Predction"
DATA = os.path.join(BASE, "Dataset", "train_smote_tomek.csv")
FL = os.path.join(BASE, "Federated_Learning")
OUT = os.path.join(BASE, "Results")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA)
X = df.drop(columns=["Asthma"])
y = df["Asthma"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
scaler = StandardScaler()
scaler.fit(Xtr)
Xte = scaler.transform(Xte)
yte = np.asarray(yte).astype(int)

def make_model():
    m = keras.Sequential([
        keras.layers.Input(shape=(X.shape[1],)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dropout(0.30),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.20),
        keras.layers.Dense(1, activation="sigmoid")
    ])
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0005), loss="binary_crossentropy", metrics=["accuracy"])
    return m

def load_model(path):
    if not os.path.exists(path):
        print("WARNING - missing:", path)
        return None
    z = np.load(path, allow_pickle=True)
    m = make_model()
    m.set_weights([z[k] for k in z.files])
    return m

paths = {
    "Global FedAvg NN": os.path.join(FL, "best_global_fedavg_nn.npz"),
    "Client 1 Local NN": os.path.join(FL, "client1_local_nn.npz"),
    "Client 2 Local NN": os.path.join(FL, "client2_local_nn.npz"),
    "Client 3 Local NN": os.path.join(FL, "client3_local_nn.npz")
}
models = {n: load_model(p) for n, p in paths.items()}
models = {n: m for n, m in models.items() if m is not None}

probs, preds = {}, {}
for n, m in models.items():
    probs[n] = m.predict(Xte, verbose=0).ravel()
    preds[n] = (probs[n] >= 0.5).astype(int)

rows = []
for n in models:
    rows.append({
        "Model": n,
        "Accuracy": accuracy_score(yte, preds[n]),
        "Precision": precision_score(yte, preds[n], zero_division=0),
        "Recall": recall_score(yte, preds[n], zero_division=0),
        "F1": f1_score(yte, preds[n], zero_division=0),
        "ROC_AUC": roc_auc_score(yte, probs[n]),
        "PR_AUC": average_precision_score(yte, probs[n])
    })
metrics = pd.DataFrame(rows)
metrics.to_csv(os.path.join(OUT, "model_metrics.csv"), index=False)

# Global confusion matrix
cm = confusion_matrix(yte, preds["Global FedAvg NN"])
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=["No Asthma", "Asthma"]).plot(ax=ax, values_format="d", cmap="Blues", colorbar=False)
ax.set_title("Confusion Matrix - Global FedAvg Neural Network", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_matrix_global.png"), dpi=300, bbox_inches="tight")
plt.close()

# Global ROC
fpr, tpr, _ = roc_curve(yte, probs["Global FedAvg NN"])
auc = roc_auc_score(yte, probs["Global FedAvg NN"])
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, linewidth=2, label=f"Global FedAvg NN (AUC = {auc:.4f})")
plt.plot([0,1], [0,1], "--", linewidth=1)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Global FedAvg Neural Network", fontweight="bold")
plt.legend(loc="lower right"); plt.grid(alpha=0.25); plt.tight_layout()
plt.savefig(os.path.join(OUT, "roc_curve_global.png"), dpi=300, bbox_inches="tight")
plt.close()

# ROC all available models
plt.figure(figsize=(8,7))
for n in models:
    f, t, _ = roc_curve(yte, probs[n])
    a = roc_auc_score(yte, probs[n])
    plt.plot(f, t, linewidth=2, label=f"{n} (AUC = {a:.4f})")
plt.plot([0,1], [0,1], "--", linewidth=1, label="Random classifier")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison - Local vs Global", fontweight="bold")
plt.legend(loc="lower right", fontsize=9); plt.grid(alpha=0.25); plt.tight_layout()
plt.savefig(os.path.join(OUT, "roc_curve_all_models.png"), dpi=300, bbox_inches="tight")
plt.close()

# Precision-recall
plt.figure(figsize=(8,7))
for n in models:
    p, r, _ = precision_recall_curve(yte, probs[n])
    a = average_precision_score(yte, probs[n])
    plt.plot(r, p, linewidth=2, label=f"{n} (AP = {a:.4f})")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison", fontweight="bold")
plt.legend(loc="lower left", fontsize=9); plt.grid(alpha=0.25); plt.tight_layout()
plt.savefig(os.path.join(OUT, "precision_recall_curve.png"), dpi=300, bbox_inches="tight")
plt.close()

# Accuracy comparison
names = metrics["Model"].tolist()
vals = (metrics["Accuracy"] * 100).tolist()
plt.figure(figsize=(9,6))
bars = plt.bar(names, vals)
plt.ylabel("Accuracy (%)"); plt.title("Local Neural Networks vs Global FedAvg Neural Network", fontweight="bold")
plt.ylim(max(0, min(70, min(vals)-10)), 100); plt.xticks(rotation=15, ha="right")
for b,v in zip(bars,vals): plt.text(b.get_x()+b.get_width()/2, v+0.5, f"{v:.2f}%", ha="center", fontweight="bold")
plt.grid(axis="y", alpha=0.25); plt.tight_layout()
plt.savefig(os.path.join(OUT, "local_vs_global_accuracy.png"), dpi=300, bbox_inches="tight")
plt.close()

# Precision/Recall/F1
x = np.arange(len(names)); w = 0.25
plt.figure(figsize=(10,6))
plt.bar(x-w, metrics["Precision"]*100, w, label="Precision")
plt.bar(x, metrics["Recall"]*100, w, label="Recall")
plt.bar(x+w, metrics["F1"]*100, w, label="F1 Score")
plt.ylabel("Score (%)"); plt.title("Precision, Recall and F1 Comparison", fontweight="bold")
plt.xticks(x, names, rotation=15, ha="right"); plt.ylim(0,100); plt.legend(); plt.grid(axis="y", alpha=0.25); plt.tight_layout()
plt.savefig(os.path.join(OUT, "local_vs_global_metrics.png"), dpi=300, bbox_inches="tight")
plt.close()

report = classification_report(yte, preds["Global FedAvg NN"], target_names=["No Asthma","Asthma"], digits=4, zero_division=0)
with open(os.path.join(OUT, "classification_report_global.txt"), "w", encoding="utf-8") as f:
    f.write("Global FedAvg Neural Network\n\n" + report)

tn, fp, fn, tp = cm.ravel()
print("\n==========================================")
print("GLOBAL FEDAVG EVALUATION")
print("==========================================")
print(f"TN: {tn}   FP: {fp}   FN: {fn}   TP: {tp}")
print(f"Accuracy : {accuracy_score(yte,preds['Global FedAvg NN'])*100:.2f}%")
print(f"Precision: {precision_score(yte,preds['Global FedAvg NN'],zero_division=0)*100:.2f}%")
print(f"Recall   : {recall_score(yte,preds['Global FedAvg NN'],zero_division=0)*100:.2f}%")
print(f"F1       : {f1_score(yte,preds['Global FedAvg NN'],zero_division=0)*100:.2f}%")
print(f"ROC-AUC  : {auc:.4f}")
print("\nAll model metrics:")
print(metrics.to_string(index=False))
print("\nResults saved to:", OUT)
print("==========================================")
