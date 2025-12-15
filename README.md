# 🖐️ SignAI: Real-Time ASL Digit Recognizer

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EE4C2C?logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95-009688?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-green)

A robust Computer Vision system that recognizes American Sign Language (ASL) digits (0-9) in real-time via webcam. Engineered from scratch using PyTorch and served via an async FastAPI backend.

**[🔴 Live Demo](https://sign-language-recognizer.onrender.com)** *(Note: Free tier server may take 30s to wake up)*

---

## ⚡ Key Features

* **Custom Data Pipeline:** Implemented a robust `Dataset` class to handle raw image ingestion, specifically solving directory sorting issues (Label Scramble) and domain shift via Grayscale conversion.
* **Production-Ready Inference:** Deployed a **FastAPI** microservice handling asynchronous image blobs from a Javascript frontend.
* **Robust Preprocessing:** Uses strict 64x64 cropping and dynamic data augmentation (Rotation +/- 10°, Lighting Jitter) to ensure the model generalizes to real-world webcam conditions.
* **Lightweight CNN:** Custom 3-layer Convolutional Neural Network optimized for low-latency CPU inference (works on non-GPU instances).

---

## 🛠️ Architecture

### The Tech Stack
* **Training:** PyTorch, Torchvision, NumPy
* **Backend:** FastAPI, Uvicorn
* **Frontend:** HTML5, TailwindCSS, Vanilla JS (Canvas API for cropping)
* **Deployment:** Docker / Render

### Project Structure
```text
sign-language-recognizer/
├── data/               # Raw training/testing images (gitignored)
├── models/             # Serialized .pth artifacts
├── src/
│   ├── data.py         # Custom Dataset Loader (Grayscale & Sorted)
│   ├── model.py        # CNN Architecture (Conv2d -> Linear)
│   └── __init__.py
├── api.py              # FastAPI Entry Point (Inference)
├── train.py            # Training Loop & Validation
├── index.html          # Interactive Frontend
└── requirements.txt    # Production Dependencies
