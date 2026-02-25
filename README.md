MNIST Digit Classifier using Keras
Overview

This project implements a simple neural network using Keras to classify handwritten digits from the MNIST dataset. The model is built using a fully connected architecture and trained on grayscale images of handwritten numbers.

Dataset

The project uses the MNIST dataset, which contains:

60,000 training images

10,000 testing images

28x28 grayscale handwritten digit images (0–9)

The dataset is automatically loaded using Keras from TensorFlow.

Model Architecture

Input layer: 784 neurons (28x28 image flattened)

Hidden layer: 100 neurons with ReLU activation

Output layer: 10 neurons with Softmax activation

Training Configuration

Loss function: Categorical Crossentropy

Optimizer: Adam

Batch size: 128

Epochs: 30

Evaluation metric: Accuracy

Technologies Used

Python

NumPy

Matplotlib

TensorFlow / Keras

How to Run

Install dependencies:

pip install -r requirements.txt

Run the program:

python main.py

Expected Output

The model trains on the MNIST dataset and then predicts the label of a test image. The predicted digit is printed in the console, and the corresponding image is displayed using Matplotlib
