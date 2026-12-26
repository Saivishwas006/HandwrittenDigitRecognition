
from pathlib import Path

import tensorflow as tf

# Make training reproducible
tf.keras.utils.set_random_seed(42)

# 1. Load the MNIST handwritten-digit dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

# 2. Normalize pixel values from 0–255 to 0–1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# CNNs expect an explicit channel dimension: (28, 28, 1)
x_train = x_train[..., tf.newaxis]
x_test = x_test[..., tf.newaxis]

# 3. Build the CNN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32, kernel_size=3, activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(pool_size=2),

    tf.keras.layers.Conv2D(
        64, kernel_size=3, activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(pool_size=2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(10, activation="softmax")
])

# 4. Configure training
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 5. Display the architecture
model.summary()

# 6. Train the model
model.fit(
    x_train,
    y_train,
    epochs=8,
    batch_size=128,
    validation_split=0.1
)

# 7. Evaluate on unseen test images
loss, accuracy = model.evaluate(
    x_test, y_test, verbose=0
)

print(f"\nTest accuracy: {accuracy:.2%}")
print(f"Test loss: {loss:.4f}")

# 8. Save the CNN beside this script
model_path = Path(__file__).resolve().parent / "handwritten.keras"
model.save(model_path)

print(f"\nCNN saved to: {model_path}")
