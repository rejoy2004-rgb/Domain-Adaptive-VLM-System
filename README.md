# Domain-Adaptive VLM System (LLaVA-1.5 Fine-Tuning + Inference API)

This project is a complete, interactive simulation and playground of a Domain-Adaptive Vision-Language Model (VLM) system, mirroring the core components of real-world production setups:
1. **Interactive Annotation Workspace** (Label Studio clone)
2. **Programmatic Data Augmentation** (using Pillow to simulate Albumentations)
3. **LoRA/QLoRA Training Visualizer** (demonstrating mAP improvement from 0.61 to 0.82)
4. **FastAPI Inference REST API** with structured JSON output, post-hoc temperature scaling calibration (ECE < 0.08), and 4-bit quantization latency tracking (280ms vs 480ms).

---

## How to Run the Project

### Prerequisites
Make sure you have **Python 3.8+** installed on your system.

### 1. Install Dependencies
Open your command prompt or terminal in this folder and run:
```bash
pip install -r requirements.txt
```

### 2. Run the Server
Start the FastAPI server:
```bash
uvicorn main:app --reload
```

### 3. Open in Browser
Open your browser and navigate to:
```
http://localhost:8000
```

---

## Project Structure
- `main.py`: The FastAPI backend serving the web application and REST API endpoints.
- `static/`: Frontend web resources.
  - `index.html`: Dashboard markup.
  - `styles.css`: Dark-themed premium CSS styling.
  - `app.js`: Interactive dashboard logic, canvas editor, and charting.
- `requirements.txt`: Python package requirements.
- `Dockerfile`: Container configuration for production deployment.
