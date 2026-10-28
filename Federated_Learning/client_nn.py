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

EPOCHS = 10
BATCH_SIZE = 32


# ============================================================
# LOCAL MODEL SAVE PATHS
# ============================================================

LOCAL_MODEL_PATHS = {

    1: r"C:\Users\syed ali\OneDrive\Documents\Desktop\Astma_Predction"
       r"\Federated_Learning\client1_local_nn.npz",

    2: r"C:\Users\syed ali\OneDrive\Documents\Desktop\Astma_Predction"
       r"\Federated_Learning\client2_local_nn.npz",

    3: r"C:\Users\syed ali\OneDrive\Documents\Desktop\Astma_Predction"
       r"\Federated_Learning\client3_local_nn.npz"
}


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Asthma"])
y = df["Asthma"]


# ============================================================
# SAME GLOBAL TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


# ============================================================
# SAME SCALER
# ============================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

y_train = np.array(y_train)

y_test = np.array(y_test)


print("\n==========================================")
print("GLOBAL DATA")
print("==========================================")

print(
    f"Global Training Samples : {len(X_train)}"
)

print(
    f"Global Testing Samples  : {len(X_test)}"
)

print("==========================================")


# ============================================================
# BALANCED CLIENT PARTITIONS
# ============================================================

rng = np.random.RandomState(42)


class_0_indices = np.where(
    y_train == 0
)[0]

class_1_indices = np.where(
    y_train == 1
)[0]


rng.shuffle(class_0_indices)

rng.shuffle(class_1_indices)


client_partitions = [

    []

    for _ in range(NUM_CLIENTS)

]


# ------------------------------------------------------------
# DISTRIBUTE CLASS 0
# ------------------------------------------------------------

for i, index in enumerate(class_0_indices):

    client_partitions[
        i % NUM_CLIENTS
    ].append(index)


# ------------------------------------------------------------
# DISTRIBUTE CLASS 1
# ------------------------------------------------------------

for i, index in enumerate(class_1_indices):

    client_partitions[
        i % NUM_CLIENTS
    ].append(index)


client_partitions = [

    np.array(indices)

    for indices in client_partitions

]


# ============================================================
# SHOW CLIENT DISTRIBUTION
# ============================================================

print("\n==========================================")
print("BALANCED CLIENT TRAINING DISTRIBUTION")
print("==========================================")


for i, indices in enumerate(
    client_partitions
):

    labels = y_train[indices]


    class_0_count = np.sum(
        labels == 0
    )

    class_1_count = np.sum(
        labels == 1
    )


    print(

        f"Client {i + 1}: "

        f"Total={len(indices)}, "

        f"Class 0={class_0_count}, "

        f"Class 1={class_1_count}"

    )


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
# FLOWER CLIENT
# ============================================================

class FlowerClient(fl.client.NumPyClient):


    def __init__(self, client_id):

        self.client_id = client_id


        # ----------------------------------------------------
        # GET CLIENT TRAINING DATA
        # ----------------------------------------------------

        indices = client_partitions[
            client_id - 1
        ]


        self.X_local = X_train[
            indices
        ]

        self.y_local = y_train[
            indices
        ]


        # ----------------------------------------------------
        # SPLIT ONLY CLIENT TRAINING DATA
        #
        # IMPORTANT:
        # The global X_test/y_test is NOT split.
        # ----------------------------------------------------

        (
            self.X_local_train,

            _,

            self.y_local_train,

            _

        ) = train_test_split(

            self.X_local,

            self.y_local,

            test_size=0.20,

            random_state=42,

            stratify=self.y_local

        )


        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        self.model = create_model()


    # ========================================================
    # GET PARAMETERS
    # ========================================================

    def get_parameters(self, config):

        return self.model.get_weights()


    # ========================================================
    # FEDAVG TRAINING
    # ========================================================

    def fit(

        self,

        parameters,

        config

    ):

        # ----------------------------------------------------
        # RECEIVE GLOBAL MODEL
        # ----------------------------------------------------

        self.model.set_weights(
            parameters
        )


        # ----------------------------------------------------
        # TRAIN ONLY ON THIS CLIENT'S DATA
        # ----------------------------------------------------

        self.model.fit(

            self.X_local_train,

            self.y_local_train,

            epochs=EPOCHS,

            batch_size=BATCH_SIZE,

            verbose=0

        )


        print(

            f"\nClient {self.client_id} "

            f"completed local training"

        )


        return (

            self.model.get_weights(),

            len(self.X_local_train),

            {}

        )


    # ========================================================
    # EVALUATION
    #
    # IMPORTANT:
    # ALL CLIENTS USE THE SAME GLOBAL TEST SET
    # ========================================================

    def evaluate(

        self,

        parameters,

        config

    ):

        # ----------------------------------------------------
        # RECEIVE GLOBAL FEDAVG MODEL
        # ----------------------------------------------------

        self.model.set_weights(
            parameters
        )


        # ----------------------------------------------------
        # SAME GLOBAL TEST DATA
        # ----------------------------------------------------

        probabilities = self.model.predict(

            X_test,

            verbose=0

        ).flatten()


        predictions = (

            probabilities >= 0.5

        ).astype(int)


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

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


        loss = self.model.evaluate(

            X_test,

            y_test,

            verbose=0

        )[0]


        print("\n==========================================")

        print(

            f"CLIENT {self.client_id} "

            f"- GLOBAL TEST SET EVALUATION"

        )

        print("==========================================")


        print(

            f"Accuracy  : "

            f"{accuracy * 100:.2f}%"

        )


        print(

            f"Precision : "

            f"{precision * 100:.2f}%"

        )


        print(

            f"Recall    : "

            f"{recall * 100:.2f}%"

        )


        print(

            f"F1 Score  : "

            f"{f1 * 100:.2f}%"

        )


        print(

            f"Loss      : "

            f"{loss:.4f}"

        )


        print("==========================================")


        return (

            loss,

            len(X_test),

            {

                "accuracy": accuracy,

                "precision": precision,

                "recall": recall,

                "f1": f1

            }

        )


# ============================================================
# CLIENT NUMBER
# ============================================================

client_number = int(

    input(

        "\nEnter client number (1, 2, or 3): "

    )

)


if client_number not in [1, 2, 3]:

    raise ValueError(

        "Client number must be 1, 2, or 3."

    )


# ============================================================
# CREATE CLIENT
# ============================================================

client = FlowerClient(

    client_number

)


# ============================================================
# INDEPENDENT LOCAL MODEL
#
# This model is trained ONLY on this client's data.
# It is saved for local-vs-global evaluation.
# ============================================================

independent_model = create_model()


independent_model.fit(

    client.X_local_train,

    client.y_local_train,

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    verbose=0

)


independent_weights = (

    independent_model.get_weights()

)


np.savez(

    LOCAL_MODEL_PATHS[client_number],

    *independent_weights

)


# ============================================================
# EVALUATE INDEPENDENT LOCAL MODEL
# ON SAME GLOBAL TEST SET
# ============================================================

local_probabilities = (

    independent_model.predict(

        X_test,

        verbose=0

    ).flatten()

)


local_predictions = (

    local_probabilities >= 0.5

).astype(int)


local_accuracy = accuracy_score(

    y_test,

    local_predictions

)


local_precision = precision_score(

    y_test,

    local_predictions,

    zero_division=0

)


local_recall = recall_score(

    y_test,

    local_predictions,

    zero_division=0

)


local_f1 = f1_score(

    y_test,

    local_predictions,

    zero_division=0

)


print("\n==========================================")

print(

    f"CLIENT {client_number} "

    f"INDEPENDENT LOCAL MODEL"

)

print("==========================================")


print(

    f"Accuracy  : "

    f"{local_accuracy * 100:.2f}%"

)


print(

    f"Precision : "

    f"{local_precision * 100:.2f}%"

)


print(

    f"Recall    : "

    f"{local_recall * 100:.2f}%"

)


print(

    f"F1 Score  : "

    f"{local_f1 * 100:.2f}%"

)


print("==========================================")


print(

    f"\nIndependent Client {client_number} "

    f"model saved."

)

print(

    LOCAL_MODEL_PATHS[client_number]

)


# ============================================================
# START FLOWER CLIENT
# ============================================================

fl.client.start_client(

    server_address="127.0.0.1:8080",

    client=client.to_client()

)