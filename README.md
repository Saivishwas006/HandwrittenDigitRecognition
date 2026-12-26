# Handwritten Digit Recognition

A handwritten digit recognition project built using Python and TensorFlow/Keras. This project explores two neural network approaches — a Dense Neural Network (DNN) and a Convolutional Neural Network (CNN) — trained to recognize handwritten digits from 0 to 9 using the MNIST dataset.

It also includes a desktop GUI for making predictions on custom digit images and tools for inspecting and visualizing neural network weights.

## Features

- CNN-based handwritten digit recognition.
- Pre-trained Dense Neural Network and CNN models.
- Desktop GUI built with Tkinter.
- Image selection and preview.
- Prediction with model confidence score.
- DNN and CNN accuracy and inference-time comparison.
- Neural network weight and bias inspection.
- Interactive visualization of individual neuron weights.

## How It Works

1. The user selects an image containing a handwritten digit.
2. OpenCV converts the image to grayscale.
3. The image is resized to 28 × 28 pixels.
4. The image is inverted and normalized to match the model's input format.
5. The trained CNN processes the image and predicts the digit.
6. The GUI displays the predicted digit and its highest Softmax output.

**Note:** The preprocessing is designed around MNIST-style images. Arbitrary handwriting may produce less reliable predictions.

## Screenshots

### Project Structure

![Project Structure](screenshots/01-project-structure.png)

### CNN Training

![Training Code](screenshots/02-training-code.png)

![Training Output](screenshots/03-training-output.png)

### Model Comparison

![Model Comparison](screenshots/04-model-comparison.png)

### Prediction GUI

![Initial GUI](screenshots/05-gui-initial.png)

![Digit Selection](screenshots/06-digit-selection.png)

![Prediction Result](screenshots/07-prediction-result.png)

## Models

This project contains two trained models.

### 1. Dense Neural Network (DNN)

A fully connected neural network that processes the 28 × 28 MNIST images.

Saved model: `handwritten_dense.keras`

### 2. Convolutional Neural Network (CNN)

A CNN designed to learn spatial features and patterns in handwritten digits.

**Architecture:**

- Input layer: 28 × 28 × 1
- Conv2D: 32 filters, 3 × 3 kernel, ReLU
- MaxPooling2D: 2 × 2
- Conv2D: 64 filters, 3 × 3 kernel, ReLU
- MaxPooling2D: 2 × 2
- Flatten
- Dense: 128 neurons, ReLU
- Dropout: 0.3
- Output: 10 neurons, Softmax

Saved model: `handwritten.keras`

The CNN is trained for 8 epochs using the Adam optimizer and sparse categorical cross-entropy loss.

## Model Comparison

Both models were evaluated using the same 10,000 images from the MNIST test dataset.

| Metric | DNN | CNN |
|---|---:|---:|
| Test Accuracy | 97.82% | 99.07% |
| Correct Predictions | 9,782 / 10,000 | 9,907 / 10,000 |
| Prediction Time | 0.300 seconds | 0.738 seconds |
| Average Time per Image | 0.030 ms | 0.074 ms |

The CNN achieved 1.25 percentage points higher test accuracy than the DNN, correctly classifying 125 additional test images.

The DNN had lower inference time in this particular benchmark.

*Note: Inference timings depend on the hardware and execution environment. They are measurements from one run, not guaranteed performance figures.*

## Project Structure

```text
HandwrittenDigitRecognition/
│
├── screenshots/
│   ├── 01-project-structure.png
│   ├── 02-training-code.png
│   ├── 03-training-output.png
│   ├── 04-model-comparison.png
│   ├── 05-gui-initial.png
│   ├── 06-digit-selection.png
│   └── 07-prediction-result.png
│
├── Digit0.png
├── Digit1.png
├── Digit2.png
├── Digit3.png
├── Digit4.png
├── Digit5.png
├── Digit6.png
├── Digit7.png
├── Digit8.png
├── Digit9.png
│
├── handwritten.keras
├── handwritten_dense.keras
│
├── train_model.py
├── predict_digit.py
├── compare_models.py
├── inspect_model.py
├── visualize_weights.py
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Installation

### Requirements

The project was tested with:

- Python 3.14.7
- TensorFlow 2.22.0rc0
- NumPy 2.5.4
- OpenCV 5.0.0.93
- Pillow 13.0.0
- Matplotlib 3.11.2

### 1. Clone the repository

```powershell
git clone https://github.com/Saivishwas006/HandwrittenDigitRecognition.git

cd HandwrittenDigitRecognition
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## Usage

### Run the digit recognition GUI

```powershell
python predict_digit.py
```

Select an image containing a handwritten digit. The application displays the image, predicted digit and model confidence.

**Supported image formats:**

- PNG
- JPG
- JPEG
- BMP

The GUI uses the saved CNN model.

### Train the CNN

```powershell
python train_model.py
```

This script downloads the MNIST dataset through Keras if it is not already available, trains the CNN and saves it as `handwritten.keras`.

### Compare the models

```powershell
python compare_models.py
```

Compares the DNN and CNN using the MNIST test dataset.

### Inspect DNN weights

```powershell
python inspect_model.py
```

Prints the weight and bias arrays of the trained Dense Neural Network.

### Visualize DNN weights

```powershell
python visualize_weights.py
```

Opens an interactive viewer that displays individual neurons' weights as 28 × 28 visualizations.

## Important Notes

- The original DNN training script is no longer available. The pre-trained DNN model is included, but its original training process cannot currently be reproduced from this repository.
- The CNN training script is included and can be executed independently.
- The GUI uses basic image resizing, grayscale conversion, inversion and normalization. Custom handwriting may not always match the MNIST dataset's image characteristics.
- The displayed confidence is the highest Softmax output, not a guarantee that the prediction is correct.
- The reported MNIST test accuracy should not be interpreted as accuracy on arbitrary real-world handwritten images.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- Pillow
- Matplotlib
- Tkinter
- MNIST Dataset

## Future Improvements

- Improve preprocessing for custom handwritten images.
- Add more robust handling of different handwriting styles.
- Improve prediction performance on difficult handwritten digits.
- Add more model architectures for comparison.
- Make the DNN training process reproducible.

## License

This project is available under the MIT License. See the [LICENSE](LICENSE) file for details.
