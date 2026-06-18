# Domain-Adaptive VLM System

### LLaVA-1.5 Fine-Tuning, Quantized Inference API, Calibration & MLOps Simulation

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![LoRA](https://img.shields.io/badge/LoRA-QLoRA-orange)
![VLM](https://img.shields.io/badge/Vision--Language-Model-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

# Overview

The **Domain-Adaptive VLM System** is a full-stack simulation of a production-grade Vision-Language Model (VLM) workflow. The project demonstrates the complete lifecycle of developing, adapting, deploying, and calibrating a domain-specific VLM using modern AI engineering practices.

The system is inspired by real-world deployments of multimodal models such as **LLaVA-1.5**, **GPT-4V**, **Qwen-VL**, and **BLIP**, showcasing how domain adaptation, parameter-efficient fine-tuning, inference optimization, and confidence calibration are integrated into enterprise AI pipelines.

This project serves as an interactive portfolio demonstrating expertise in:

* Computer Vision
* Vision-Language Models (VLMs)
* LoRA / QLoRA Fine-Tuning
* FastAPI Model Serving
* Quantization
* Confidence Calibration
* MLOps Workflows
* Interactive Data Annotation

---

# Key Features

## Interactive Dataset & Annotation Workspace

* Upload domain-specific images
* Draw bounding boxes on objects
* Assign semantic labels
* Simulate dataset creation workflows
* Save annotations for training

### Supported Classes

* 👷 Worker
* 🪖 Helmet
* 🦺 Safety Vest

---

## Programmatic Data Augmentation

Simulates Albumentations-style pipelines using Pillow.

### Available Augmentations

* Rotation
* Brightness Adjustment
* Contrast Adjustment
* Gaussian Blur
* Gaussian Noise
* Grayscale Conversion

### Purpose

Improves model robustness by exposing the model to:

* Lighting variation
* Sensor noise
* Camera blur
* Perspective shifts
* Environmental changes

---

## LoRA / QLoRA Fine-Tuning Simulator

Demonstrates parameter-efficient adaptation of a large Vision-Language Model.

### Base Model

LLaVA-1.5-7B

### Fine-Tuning Configuration

| Parameter            | Value          |
| -------------------- | -------------- |
| Quantization         | 4-bit QLoRA    |
| LoRA Rank (r)        | 8              |
| LoRA Alpha           | 16             |
| Target Modules       | q_proj, v_proj |
| Trainable Parameters | 28,520,448     |
| Total Parameters     | 7,028,520,448  |
| Trainable Ratio      | 0.405%         |

### Simulated Training Metrics

* Loss Reduction
* Validation mAP Improvement
* Epoch Monitoring
* Training Logs

### Performance

| Metric               | Value  |
| -------------------- | ------ |
| Initial mAP          | 0.61   |
| Final mAP            | 0.82   |
| Relative Improvement | +34.4% |

---

## FastAPI Inference API

Provides REST-based model serving architecture.

### Endpoints

#### Image Prediction

```http
POST /predict
```

Returns structured detection results.

Example:

```json
{
  "label": "helmet",
  "confidence": 0.92,
  "bbox": [120, 90, 50, 50]
}
```

#### Image Augmentation

```http
POST /augment
```

Applies augmentation pipeline and returns transformed image.

---

## Structured Prediction Output

The system generates machine-readable outputs suitable for downstream systems.

Example:

```json
{
  "category": "worker",
  "bbox": [110, 80, 210, 360],
  "confidence": 0.94,
  "calibrated_probability": 0.89
}
```

Applications:

* Safety Monitoring Systems
* Automated Alerts
* Construction Site Analytics
* Smart Surveillance

---

## Quantized Inference Simulation

Demonstrates deployment optimization using low-bit quantization.

### Comparison

| Model Variant   | Latency |
| --------------- | ------- |
| Full Precision  | 480 ms  |
| 4-bit Quantized | 280 ms  |

### Benefits

* Reduced Memory Usage
* Faster Inference
* Lower Deployment Cost
* Edge Device Compatibility

---

## Expected Calibration Error (ECE)

Evaluates reliability of model confidence estimates.

### Calibration Technique

Temperature Scaling

```math
softmax(logits / T)
```

### Results

| State        | ECE   |
| ------------ | ----- |
| Uncalibrated | 0.152 |
| Calibrated   | 0.054 |

### Improvement

64.5% reduction in calibration error.

---

# System Architecture

```text
                    ┌─────────────────────┐
                    │  Domain Images      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Annotation Tool     │
                    │ Bounding Boxes      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Data Augmentation   │
                    │ Rotation, Blur      │
                    │ Noise, Contrast     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ LoRA Fine-Tuning    │
                    │ LLaVA-1.5-7B        │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Quantization        │
                    │ 4-bit QLoRA         │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ FastAPI Inference   │
                    │ Structured JSON     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Temperature Scaling │
                    │ ECE Optimization    │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Production Output   │
                    └─────────────────────┘
```

---

# Project Structure

```text
Domain-Adaptive-VLM-System/
│
├── main.py
├── requirements.txt
├── Dockerfile
├── README.md
│
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
│
└── assets/
```

---

# Technology Stack

## Backend

* FastAPI
* Uvicorn
* Python

## Frontend

* HTML5
* CSS3
* JavaScript

## Image Processing

* Pillow (PIL)

## Visualization

* Chart.js

## ML Concepts Demonstrated

* Vision-Language Models
* LoRA
* QLoRA
* Quantization
* Temperature Scaling
* Confidence Calibration
* mAP Evaluation

---

# Installation

Clone repository:

```bash
git clone https://github.com/<your-username>/Domain-Adaptive-VLM-System.git
```

Move into project directory:

```bash
cd Domain-Adaptive-VLM-System
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run FastAPI server:

```bash
uvicorn main:app --reload
```

Open browser:

```text
http://localhost:8000
```

---

# Testing Workflow

### 1. Dataset & Labeling

* Upload image
* Draw bounding boxes
* Assign labels
* Save annotations

### 2. Augmentation

* Apply transformations
* Observe updated image

### 3. LoRA Training

* Start training simulation
* Monitor loss
* Monitor validation mAP

### 4. Model Playground

* Upload image
* Run inference API
* Review structured outputs

### 5. Calibration

* Adjust temperature parameter
* Observe ECE reduction
* Analyze reliability diagrams

---

# Resume Highlights

This project demonstrates practical understanding of:

* Vision-Language Models (VLMs)
* Domain Adaptation
* Parameter-Efficient Fine-Tuning
* Quantized Model Deployment
* FastAPI Model Serving
* Confidence Calibration
* MLOps Workflows
* Computer Vision Data Pipelines

---

# Future Enhancements

* Real LLaVA Integration
* HuggingFace Transformers Backend
* PEFT LoRA Training
* ONNX Runtime Deployment
* TensorRT Optimization
* Kubernetes Serving
* GPU Monitoring Dashboard
* Active Learning Pipeline

---

# License

MIT License

---

# Author

**Rejoy Besra**

Integrated Dual Degree, Biotechnology
Indian Institute of Technology Kharagpur (IIT KGP)

GitHub: https://github.com/rejoy2004-rgb
