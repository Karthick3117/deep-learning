import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    GlobalAveragePooling1D,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.callbacks import EarlyStopping

# 1. Load Dataset
df = pd.read_csv("text_data.csv")

# Expected columns: text, label
texts = df["text"].astype(str).values
labels = df["label"].values

# 2. Encode Labels
encoder = LabelEncoder()
y = encoder.fit_transform(labels)

# 3. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Tokenization
tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")

tokenizer.fit_on_texts(X_train)

train_seq = tokenizer.texts_to_sequences(X_train)
test_seq = tokenizer.texts_to_sequences(X_test)

# 5. Padding
max_length = 100

X_train_pad = pad_sequences(
    train_seq,
    maxlen=max_length,
    padding="post"
)

X_test_pad = pad_sequences(
    test_seq,
    maxlen=max_length,
    padding="post"
)

# 6. Build Neural Network
model = Sequential([
    Embedding(10000, 64, input_length=max_length),

    GlobalAveragePooling1D(),

    Dense(128, activation="relu"),

    BatchNormalization(),

    Dropout(0.5),

    Dense(64, activation="relu"),

    Dropout(0.3),

    Dense(len(encoder.classes_), activation="softmax")
])

# 7. Compile Model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 8. Early Stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# 9. Train Model
history = model.fit(
    X_train_pad,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop]
)

# 10. Evaluate Model
loss, accuracy = model.evaluate(X_test_pad, y_test)

print("Test Accuracy:", accuracy)

# 11. Plot Training Curves
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Accuracy Curves")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Loss Curves")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# 12. Test Unseen Text
sample_text = [
    "This product is excellent and amazing",
    "The service was very bad and disappointing"
]

sample_seq = tokenizer.texts_to_sequences(sample_text)

sample_pad = pad_sequences(
    sample_seq,
    maxlen=max_length,
    padding="post"
)

# 13. Prediction
predictions = model.predict(sample_pad)

for i, prediction in enumerate(predictions):

    class_index = np.argmax(prediction)

    category = encoder.inverse_transform([class_index])[0]

    confidence = np.max(prediction) * 100

    print("\nText:", sample_text[i])
    print("Predicted Category:", category)
    print("Confidence:", round(confidence, 2), "%")

# 14. Save Model
model.save("text_classifier.keras")

print("Model saved successfully!")