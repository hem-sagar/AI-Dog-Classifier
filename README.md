Project Overview

This project implements a real-time image classification system capable of distinguishing between dog and non-dog images on edge devices (Raspberry Pi).
It compares the performance of two lightweight deep learning models:

YOLOv8 — for object detection (real-time bounding box identification)

MobileNetV2 — for lightweight classification (optimized for embedded inference)

The system is designed for IoT-based animal detection, enabling on-device processing without cloud dependency, improving latency, energy efficiency, and privacy.


Key Features

Real-time image capture via PiCamera2 

Model inference and comparison between YOLOv8 and MobileNetV2

Support for model compression (quantization, pruning)

Lightweight PyTorch and OpenCV inference pipeline

Deployed on Raspberry Pi


Installation
1. Clone Repository
git clone https://github.com/hem-sagar/dog-classifier.git
cd dog-classifier

2. Install Dependencies
pip install torch torchvision ultralytics opencv-python picamera2 numpy matplotlib

Running the Models
1. MobileNetV2
python mobilenet.py
This script loads the MobileNetV2 model, performs dataset classification, and reports accuracy, loss, and confusion matrix.

2. YOLOv8 
python yolo.py
This script loads a fine-tuned YOLOv8 model and performs object detection in real-time.
Detected dogs are highlighted with bounding boxes and class labels.


Author

Hemsagar Adhikari (48482447)
