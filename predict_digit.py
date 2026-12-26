
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk

# Find the model next to this Python script
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "handwritten.keras"

model = tf.keras.models.load_model(str(MODEL_PATH))

# Main application window
root = tk.Tk()
root.title("Handwritten Digit Recognition")
root.geometry("520x600")
root.minsize(420, 520)
root.configure(bg="#f2f4f8")

selected_image = None
preview_image = None

# Title
title = tk.Label(
    root,
    text="Handwritten Digit Recognition",
    font=("Segoe UI", 19, "bold"),
    bg="#f2f4f8",
    fg="#172554"
)
title.pack(pady=(22, 6))

subtitle = tk.Label(
    root,
    text="Select a digit image and let the model predict it",
    font=("Segoe UI", 10),
    bg="#f2f4f8",
    fg="#475569"
)
subtitle.pack(pady=(0, 18))

# Image preview
image_label = tk.Label(
    root,
    text="Your image will appear here",
    font=("Segoe UI", 11),
    bg="white",
    fg="#64748b",
    width=32,
    height=12,
    relief="groove",
    bd=1
)
image_label.pack(pady=8)

# Prediction result
result_label = tk.Label(
    root,
    text="Predicted digit: —",
    font=("Segoe UI", 17, "bold"),
    bg="#f2f4f8",
    fg="#172554"
)
result_label.pack(pady=(16, 4))

confidence_label = tk.Label(
    root,
    text="Model confidence: —",
    font=("Segoe UI", 11),
    bg="#f2f4f8",
    fg="#475569"
)
confidence_label.pack(pady=4)



def choose_image():
    global selected_image, preview_image

    filename = filedialog.askopenfilename(
        title="Choose a handwritten digit image",
        filetypes=[
            ("Image files", "*.png *.jpg *.jpeg *.bmp"),
            ("All files", "*.*")
        ]
    )

    if not filename:
        return

    # Read the chosen image
    img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

    if img is None:
        messagebox.showerror(
            "Image Error",
            "Could not open this image."
        )
        return

    # Display the original image
    original = Image.open(filename).convert("RGB")
    original.thumbnail((300, 240))
    preview_image = ImageTk.PhotoImage(original)

    image_label.configure(
        image=preview_image,
        text="",
        width=300,
        height=240
    )

    # Preprocess image for the CNN
    processed = cv2.resize(img, (28, 28))
    processed = cv2.bitwise_not(processed)
    processed = processed.astype("float32") / 255.0

    # CNN input shape: (batch, height, width, channels)
    processed = processed[np.newaxis, ..., np.newaxis]

    # Predict
    prediction = model.predict(processed, verbose=0)[0]

    digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction)) * 100

    result_label.configure(
        text=f"Predicted digit: {digit}"
    )
    confidence_label.configure(
        text=f"Model confidence: {confidence:.2f}%"
    )


# Buttons
choose_button = tk.Button(
    root,
    text="Choose Image",
    command=choose_image,
    font=("Segoe UI", 12, "bold"),
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=24,
    pady=10
)
choose_button.pack(pady=(20, 10))

exit_button = tk.Button(
    root,
    text="Exit",
    command=root.destroy,
    font=("Segoe UI", 10),
    relief="flat",
    cursor="hand2",
    padx=18,
    pady=6
)
exit_button.pack(pady=(0, 18))

root.mainloop()
