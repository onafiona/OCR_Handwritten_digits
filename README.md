# Overview

This project implements a **handwritten digit recognition system** using a custom-built neural network trained on the MNIST dataset. It provides both a training pipeline and an interactive graphical user interface (GUI) that allows users to draw digits and obtain real-time predictions.

The goal of this project is to demonstrate a **complete end-to-end machine learning workflow**, including data preprocessing, model training, evaluation, and deployment in a user-facing application.
<img width="2797" height="1831" alt="Screenshot 2026-04-07 095036" src="https://github.com/user-attachments/assets/b25f4eb3-53b4-48b6-8c0d-78f3ebcd8dfe" />


# Key Features

* Custom neural network (no ML libraries)
* Configurable architecture (hidden layers & neurons)
* Training using stochastic gradient descent (SGD)
* Real-time error visualization during training
* Interactive canvas for digit drawing and prediction
* Model save/load functionality

# Technical Details

* Input: 28×28 grayscale images (flattened to 784 features)
* Output: 10-class classification (digits 0–9)
* Custom implementation of:
  * Activation functions (sigmoid, tanh)
  * Loss computation and optimization
  * Training loop with batching and validation split
 
# Run

```bash
git clone https://github.com/onafiona/OCR_Handwritten_digits.git
cd OCR_Handwritten_digits

pip install numpy matplotlib pillow

python main.py
