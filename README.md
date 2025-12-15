# 🖐️ American Sign Language Digit Recognizer

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EE4C2C?logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95-009688?logo=fastapi)

A real-time Computer Vision system that recognizes American Sign Language digits (0-9) using a custom CNN and FastAPI.

**[🔴 Try the Live Demo](https://sign-language-recognizer.onrender.com)** *(Note: The free server may take 30s to wake up)*

---

## 📸 Demo & Reference

| Live Prediction | ASL Reference |
| :---: | :---: |
| ![Live Demo](https://github.com/raffaeletw/American-Sign-Language-Digit-Recognizer/blob/main/demo_pic_8.png?raw=true) | ![ASL Digits](dataset-cover.png) |
| *Model correctly identifying "8"* | *Target gestures (0-9)* |

> **Pro Tip:** To replicate these results, use a **dark background** (e.g., a black t-shirt) to provide high contrast for the computer vision model.

---

## 🧠 CNN Architecture

The core of this project is a custom **Convolutional Neural Network (CNN)** designed to extract geometric features while being lightweight enough for CPU inference.

---

---

## 🚀 Quick Start

**1. Clone & Install**
```bash
git clone [https://github.com/raffaeletw/American-Sign-Language-Digit-Recognizer.git](https://github.com/raffaeletw/American-Sign-Language-Digit-Recognizer.git)
cd American-Sign-Language-Digit-Recognizer
pip install -r requirements.txt
