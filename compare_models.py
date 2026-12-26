
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent

MODELS = {
    "Dense Neural Network": BASE_DIR / "handwritten_dense.keras",
    "CNN": BASE_DIR / "handwritten.keras",
}

# Load the same test dataset for both models
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_test = x_test.astype("float32") / 255.0
y_test = y_test.astype("int64")

print(f"Test images: {len(x_test):,}")
print("\nMODEL COMPARISON")
print("=" * 48)

for model_name, model_path in MODELS.items():
    if not model_path.exists():
        print(f"\nMissing model: {model_path}")
        continue

    model = tf.keras.models.load_model(
        str(model_path),
        compile=False
    )

    # Adapt input shape to the model
    if len(model.input_shape) == 4:
        x_input = x_test[..., np.newaxis]
    elif len(model.input_shape) == 3:
        x_input = x_test
    else:
        raise ValueError(
            f"Unexpected input shape for {model_name}: "
            f"{model.input_shape}"
        )

    # Predict once to initialize the model before timing
    model.predict(x_input[:32], verbose=0)

    start = perf_counter()
    predictions = model.predict(x_input, batch_size=256, verbose=0)
    elapsed = perf_counter() - start

    predicted_digits = np.argmax(predictions, axis=1)
    accuracy = np.mean(predicted_digits == y_test)

    print(f"\nModel: {model_name}")
    print(f"Test accuracy: {accuracy:.2%}")
    print(f"Correct predictions: "
          f"{np.sum(predicted_digits == y_test):,}/"
          f"{len(y_test):,}")
    print(f"Prediction time: {elapsed:.3f} seconds")
    print(f"Average per image: "
          f"{elapsed / len(y_test) * 1000:.3f} ms")

    del model

print("\n" + "=" * 48)
print("Comparison complete.")
