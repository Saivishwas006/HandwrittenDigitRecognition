from pathlib import Path
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "handwritten_dense.keras"

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

for layer in model.layers:
    weights = layer.get_weights()

    if weights:
        print(f"\nLayer: {layer.name}")

        for i, array in enumerate(weights):
            print(
                f"Array {i}: shape={array.shape}, "
                f"values=\n{array}"
            )