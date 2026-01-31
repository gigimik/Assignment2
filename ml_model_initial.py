import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# =========================
# 1) Load processed dataset
# =========================
df = pd.read_csv("processed.csv")

# Remove unwanted index column if it exists
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# =========================
# 2) Split features & label
# =========================
X = df.drop(columns=["Label1"])
y = df["Label1"]

# =========================
# 3) Make sure features are numeric
#    (convert any weird columns safely)
# =========================
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# =========================
# 4) Replace INF values -> NaN
# =========================
X = X.replace([np.inf, -np.inf], np.nan)

# OPTIONAL: If there are extremely huge values that break float64,
# turn them into NaN too (very rare, but your error suggests it).
# float64 max is ~1.8e308; we use a safer threshold:
too_large = 1e308
X = X.mask(X.abs() > too_large, np.nan)

# =========================
# 5) Train / test split (STRATIFIED)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 6) Impute missing values (median)
# =========================
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# =========================
# 7) Scale features (CRITICAL)
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 8) Build neural network
# =========================
model = tf.keras.Sequential([
    tf.keras.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(250, activation="relu"),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(4, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# =========================
# 9) Train model
# =========================
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=40,
    batch_size=256,
    verbose=1
)

# =========================
# 10) Evaluate
# =========================
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")
