<img width="1440" height="900" alt="8" src="https://github.com/user-attachments/assets/ac7573c8-c637-42ab-820a-f1e954fbd31c" /># 🖐️ SignAI: Real-Time ASL Digit Recognizer

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EE4C2C?logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95-009688?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-green)

A robust Computer Vision system that recognizes American Sign Language (ASL) digits (0-9) in real-time via webcam. Engineered from scratch using PyTorch and served via an async FastAPI backend.

**[🔴 Live Demo](https://sign-language-recognizer.onrender.com)** *(Note: Free tier server may take 30s to wake up)*

---

## 📸 Demo & Reference

| System In Action | ASL Digit Reference |
| :---: | :---: |
| ![Live Demo Screenshot](<img width="1440" height="900" alt="8" src="https://github.com/user-attachments/assets/dbd9098f-1574-4d34-91a3-874a26f4de88" />)
 <br> *Real-time inference via FastAPI* | ![ASL Reference](asl_reference.jpg) <br> *The target gestures (0-9)* |

> **Note:** To replicate the results, ensure you use a **dark background** (e.g., a black t-shirt) to provide contrast for the computer vision model.

---

## 🧠 System Architecture & Schema

The project follows a classic **Microservice Inference Pattern**. The model does not live in the browser; images are captured, serialized, and processed on a Python backend.

### 1. The Pipeline
```mermaid
graph LR
    A[Webcam Feed] -->|Crop Center 200px| B(Frontend Canvas)
    B -->|Blob POST Request| C{FastAPI Server}
    C -->|Convert to Grayscale| D[Tensor Transformation]
    D -->|Inference| E[CNN Model]
    E -->|Softmax Probabilities| F[JSON Response]

### 2. The Model (CNN)
The heart of the system is a custom 3-layer Convolutional Neural Network designed to extract **geometric features** (edges, curves) while ignoring color noise.

* **Input:** `(1, 64, 64)` Grayscale Image.
* **Layer 1:** `Conv2d(1→16)` + `ReLU` + `MaxPool` → Extracts basic edges.
* **Layer 2:** `Conv2d(16→32)` + `ReLU` + `MaxPool` → Detects shapes (fingers).
* **Layer 3:** `Conv2d(32→64)` + `ReLU` + `MaxPool` → Detects complex patterns (hand signs).
* **Classifier:** `Flatten` + `Linear(4096→10)` → Maps features to digit classes.

---

## 📊 Dataset & Training

**Source:** [American Sign Language Digits (Kaggle)](https://www.kaggle.com/datasets/victoranthony/asl-digits-0-9) by Victor Anthony.

* **Structure:** 10 Classes (Digits 0-9).
* **Size:** 400x400px images (Resized to 64x64 for the model).
* **Distribution:** Balanced training set (57 images/class) and test set (13 images/class).
* **License:** CC0: Public Domain.

The dataset was chosen for its **balanced class distribution**, ensuring the model doesn't bias toward specific numbers. I implemented a strict Train/Test split to validate generalization on unseen data.

---

## 🛠️ Engineering Challenges Solved

### 1. The "Label Scramble" Bug
**Problem:** Python's `os.listdir()` reads directory names in arbitrary order (e.g., `['0', '1', '10', '2']`), causing the model to learn incorrect labels (e.g., treating folder "9" as Class 0).
**Solution:** Implemented a custom sorting lambda `key=lambda x: int(x)` in the `Dataset` loader to strictly enforce numerical ordering of class labels, instantly fixing a critical "Model Collapse" issue.

### 2. The Domain Shift (Webcam vs. Dataset)
**Problem:** The model achieved 98% accuracy on validation data but failed on the webcam. The training data had high contrast, while the webcam feed introduced lighting noise and skin tone variations.
**Solution:**
* **Grayscale Pivot:** Refactored the entire pipeline to operate in **1-Channel Grayscale**. This forces the CNN to learn *shapes* rather than *colors*.
* **Frontend Cropping:** Implemented a Javascript-based "Green Box" to crop only the region of interest, ensuring the hand fills the frame exactly as it did in the training set.

---

## 🚀 Getting Started

### Prerequisites
* Python 3.9+
* Virtual Environment (Recommended)

### 1. Clone & Install
```bash
git clone [https://github.com/raffaeletw/American-Sign-Language-Digit-Recognizer.git](https://github.com/raffaeletw/American-Sign-Language-Digit-Recognizer.git)
cd American-Sign-Language-Digit-Recognizer

# Create Virtual Env
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install Dependencies (Use numpy<2 for PyTorch compatibility)
pip install -r requirements.txt
