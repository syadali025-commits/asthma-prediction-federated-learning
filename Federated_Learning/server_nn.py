import flwr as fl

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from tensorflow import keras


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = r"C:\Users\syed ali\OneDrive\Documents\Desktop\Astma_Predction\Dataset\train_smote_tomek.csv"

NUM_CLIENTS = 3
NUM_ROUNDS = 15

BEST_GLOBAL_PATH = (
    r"C:\Users\syed ali\OneDrive\Documents\Desktop\Astma_Predction"
    r"\Federated_Learning\best_global_fedavg_nn.npz"
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Asthma"])
y = df["Asthma"]


# ============================================================
# ONE FIXED GLOBAL TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================================
# STANDARDIZATION
# ============================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

y_train = np.array(y_train)
y_test = np.array(y_test)


print("\n==========================================")
print("GLOBAL DATASET")
print("==========================================")
print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")
print("==========================================")


# ============================================================
# NEURAL NETWORK
# ============================================================

def create_model():

    model = keras.Sequential([

        keras.layers.Input(
            shape=(X_train.shape[1],)
        ),

        keras.layers.Dense(
            256,
            activation="relu"
        ),

        keras.layers.Dropout(0.30),

        keras.layers.Dense(
            128,
            activation="relu"
        ),

        keras.layers.Dropout(0.25),

        keras.layers.Dense(
            64,
            activation="relu"
        ),

        keras.layers.Dropout(0.20),

        keras.layers.Dense(
            1,
            activation="sigmoid"
        )
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.0005
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# BEST GLOBAL MODEL
# ============================================================

best_global_accuracy = -1.0
best_global_round = 0
best_global_parameters = None


# ============================================================
# GLOBAL EVALUATION
# SAME GLOBAL TEST SET
# ============================================================

def evaluate_global(
    server_round,
    parameters,
    config
):

    global best_global_accuracy
    global best_global_round
    global best_global_parameters

    model = create_model()

    model.set_weights(parameters)

    probabilities = model.predict(
        X_test,
        verbose=0
    ).flatten()

    predictions = (
        probabilities >= 0.5
    ).astype(int)


    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    loss = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )[0]


    print("\n==========================================")
    print(
        f"GLOBAL FEDAVG MODEL - ROUND {server_round}"
    )
    print("==========================================")

    print(
        f"Accuracy  : {accuracy * 100:.2f}%"
    )

    print(
        f"Precision : {precision * 100:.2f}%"
    )

    print(
        f"Recall    : {recall * 100:.2f}%"
    )

    print(
        f"F1 Score  : {f1 * 100:.2f}%"
    )

    print(
        f"Loss      : {loss:.4f}"
    )

    print("==========================================")


    # ========================================================
    # SAVE BEST GLOBAL MODEL
    # ========================================================

    if accuracy > best_global_accuracy:

        best_global_accuracy = accuracy

        best_global_round = server_round

        best_global_parameters = [
            np.copy(parameter)
            for parameter in parameters
        ]


        np.savez(
            BEST_GLOBAL_PATH,
            *best_global_parameters
        )


        print("\n*** NEW BEST GLOBAL MODEL ***")

        print(
            f"Round    : {best_global_round}"
        )

        print(
            f"Accuracy : "
            f"{best_global_accuracy * 100:.2f}%"
        )

        print(
            f"Saved to:\n{BEST_GLOBAL_PATH}"
        )

        print("******************************")


    return loss, {

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1

    }


# ============================================================
# FEDAVG STRATEGY
# ============================================================

strategy = fl.server.strategy.FedAvg(

    fraction_fit=1.0,

    fraction_evaluate=1.0,

    min_fit_clients=NUM_CLIENTS,

    min_evaluate_clients=NUM_CLIENTS,

    min_available_clients=NUM_CLIENTS,

    evaluate_fn=evaluate_global
)


# ============================================================
# START SERVER
# ============================================================

print("\n")
print("==========================================")
print(" FEDAVG + NEURAL NETWORK")
print(" ASTHMA PREDICTION")
print("==========================================")

print(
    f"Clients : {NUM_CLIENTS}"
)

print(
    f"Rounds  : {NUM_ROUNDS}"
)

print("==========================================")

print("\nStarting Flower server...\n")


history = fl.server.start_server(

    server_address="127.0.0.1:8080",

    config=fl.server.ServerConfig(
        num_rounds=NUM_ROUNDS
    ),

    strategy=strategy
)


# ============================================================
# FINAL GLOBAL RESULT
# ============================================================

print("\n")
print("==========================================")
print(" BEST GLOBAL FEDAVG MODEL")
print("==========================================")

print(
    f"Best Round    : {best_global_round}"
)

print(
    f"Best Accuracy : "
    f"{best_global_accuracy * 100:.2f}%"
)

print(
    f"Saved Model   : {BEST_GLOBAL_PATH}"
)

print("==========================================")


# ============================================================
# ROUND-BY-ROUND ACCURACY
# ============================================================

print("\n")
print("==========================================")
print(" GLOBAL ACCURACY BY ROUND")
print("==========================================")


if history.metrics_centralized:

    if "accuracy" in history.metrics_centralized:

        for round_number, accuracy in (
            history.metrics_centralized["accuracy"]
        ):

            print(
                f"Round {round_number:2d} : "
                f"{accuracy * 100:.2f}%"
            )


print("==========================================")

print("\nTraining completed.")