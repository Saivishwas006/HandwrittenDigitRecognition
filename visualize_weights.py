
import tkinter as tk
from tkinter import ttk
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Load the Dense model from the script's directory
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "handwritten_dense.keras"

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

# Find the first Dense layer
dense_layer = next(
    layer for layer in model.layers
    if isinstance(layer, tf.keras.layers.Dense)
)

weights, biases = dense_layer.get_weights()
num_neurons = weights.shape[1]
current_neuron = 0

# Create the window
root = tk.Tk()
root.title("Neural Network Weight Viewer")
root.geometry("600x680")

title = ttk.Label(root, text="", font=("Arial", 16, "bold"))
title.pack(pady=10)

fig, ax = plt.subplots(figsize=(5, 5))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(pady=10)

details = ttk.Label(root, text="")
details.pack(pady=5)


def show_neuron(index):
    global current_neuron
    current_neuron = index

    # Each neuron has 784 weights: reshape into a 28x28 map
    image = weights[:, index].reshape(28, 28)

    ax.clear()
    ax.imshow(image, cmap="coolwarm")
    ax.set_title(f"Neuron {index + 1} of {num_neurons}")
    ax.axis("off")
    title.config(text=f"Dense Layer — Neuron {index + 1}")
    details.config(text=f"Bias: {biases[index]:.5f}")
    canvas.draw()

    previous_button.config(
        state="normal" if index > 0 else "disabled"
    )
    next_button.config(
        state="normal" if index < num_neurons - 1 else "disabled"
    )


def previous_neuron():
    if current_neuron > 0:
        show_neuron(current_neuron - 1)


def next_neuron():
    if current_neuron < num_neurons - 1:
        show_neuron(current_neuron + 1)


buttons = ttk.Frame(root)
buttons.pack(pady=15)

previous_button = ttk.Button(
    buttons, text="← Previous", command=previous_neuron
)
previous_button.pack(side="left", padx=10)

next_button = ttk.Button(
    buttons, text="Next →", command=next_neuron
)
next_button.pack(side="left", padx=10)

show_neuron(0)
root.mainloop()
