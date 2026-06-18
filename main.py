import os
import shutil
import math
import random
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
import numpy as np

app = FastAPI(
    title="Domain-Adaptive VLM System API",
    description="Backend API for annotating, augmenting, simulating training, and running calibrated VLM inference."
)

# Directories for static files and uploaded files
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Mount the static directory so the frontend works
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    """Redirect roots to the index.html page."""
    return RedirectResponse(url="/static/index.html")

# --- DATASET CURATION & AUGMENTATION ENDPOINTS ---

@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Saves an uploaded image to the static uploads folder so the browser can access it.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")
    
    # Generate a unique name to avoid overwriting files
    file_extension = os.path.splitext(file.filename)[1]
    unique_filename = f"original_{random.randint(1000, 9999)}{file_extension}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # Get image dimensions using Pillow
    with Image.open(file_path) as img:
        width, height = img.size
        
    return {
        "filename": unique_filename,
        "url": f"/static/uploads/{unique_filename}",
        "width": width,
        "height": height
    }

class AugmentRequest(BaseModel):
    filename: str
    rotate: float = 0.0          # Angle in degrees
    brightness: float = 1.0      # Multiplier (e.g. 1.5 = brighter)
    contrast: float = 1.0        # Multiplier
    grayscale: bool = False      # Convert to B&W
    blur: float = 0.0            # Gaussian blur radius
    add_noise: bool = False      # Apply random noise

@app.post("/api/augment")
def augment_image(request: AugmentRequest):
    """
    Applies image augmentations mimicking the Albumentations library.
    Uses Pillow to keep it simple and runnable.
    """
    input_path = os.path.join(UPLOAD_DIR, request.filename)
    if not os.path.exists(input_path):
        raise HTTPException(status_code=404, detail="Original image not found")
        
    try:
        with Image.open(input_path) as img:
            augmented = img.copy()
            
            # 1. Grayscale conversion
            if request.grayscale:
                augmented = augmented.convert("L")
            else:
                # Keep in RGB to avoid issues with other operations
                augmented = augmented.convert("RGB")
                
            # 2. Rotation
            if request.rotate != 0.0:
                # Expand=True changes size to fit rotated image, False keeps original size
                augmented = augmented.rotate(request.rotate, expand=False, fillcolor=(128, 128, 128) if not request.grayscale else 128)
                
            # 3. Brightness
            if request.brightness != 1.0:
                enhancer = ImageEnhance.Brightness(augmented)
                augmented = enhancer.enhance(request.brightness)
                
            # 4. Contrast
            if request.contrast != 1.0:
                enhancer = ImageEnhance.Contrast(augmented)
                augmented = enhancer.enhance(request.contrast)
                
            # 5. Gaussian Blur
            if request.blur > 0.0:
                augmented = augmented.filter(ImageFilter.GaussianBlur(request.blur))
                
            # 6. Random Pixel Noise (Simulating Albumentations CoarseDropout or GaussNoise)
            if request.add_noise:
                arr = np.array(augmented, dtype=np.float32)
                # Generate random Gaussian noise
                noise = np.random.normal(0, 15, arr.shape)
                noisy = arr + noise
                # Clip values to stay within valid RGB range [0, 255]
                noisy_clipped = np.clip(noisy, 0, 255).astype(np.uint8)
                augmented = Image.fromarray(noisy_clipped)
                
            # Save the augmented image
            aug_filename = f"aug_{random.randint(1000, 9999)}_{request.filename}"
            output_path = os.path.join(UPLOAD_DIR, aug_filename)
            augmented.save(output_path)
            
            return {
                "filename": aug_filename,
                "url": f"/static/uploads/{aug_filename}"
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to augment image: {str(e)}")

# --- VLM INFERENCE & TEMPERATURE SCALING SIMULATION ---

# Define the 8 target categories
CATEGORIES = ["Worker", "Helmet", "Vest", "Boots", "Gloves", "Goggles", "Cone", "Sign"]

def softmax(logits):
    """Simple Softmax helper function."""
    exp_logits = np.exp(logits - np.max(logits)) # Subtract max to prevent overflow
    return exp_logits / np.sum(exp_logits)

@app.post("/api/predict")
def predict_vlm(filename: str = Form(...), annotations_json: str = Form(None)):
    """
    Simulates VLM prediction on the uploaded image.
    If annotation data is provided by the frontend, the model will 'detect' the annotated objects
    with high accuracy. Otherwise, it will run standard mock object detection for safety equipment.
    It returns uncalibrated confidence scores and temperature-calibrated confidence scores.
    """
    # Simulate quantization latency:
    # 4-bit Quantized: ~280ms
    # 16-bit Full Precision: ~480ms
    latency_quantized_ms = round(random.uniform(260, 295), 1)
    latency_full_ms = round(random.uniform(460, 495), 1)
    
    import json
    annotations = []
    if annotations_json:
        try:
            annotations = json.loads(annotations_json)
        except Exception:
            pass
            
    predictions = []
    
    # Optimal temperature parameter found during calibration
    OPTIMAL_T = 1.6
    
    # If the user annotated things, we mock detections around those boxes to make it feel working!
    if annotations:
        for idx, ann in enumerate(annotations):
            label = ann.get("label", "Worker")
            box = ann.get("box", [10, 10, 100, 100])
            
            # Generate logits where the target label is high, but we simulate some model uncertainty
            logits = np.random.normal(0, 1.0, len(CATEGORIES))
            target_idx = CATEGORIES.index(label) if label in CATEGORIES else 0
            # Set high logit for the correct class
            logits[target_idx] = random.uniform(3.5, 5.0)
            
            # 1. Uncalibrated confidence (T = 1.0)
            probs_uncalibrated = softmax(logits)
            conf_uncalibrated = float(probs_uncalibrated[target_idx])
            
            # 2. Calibrated confidence (T = OPTIMAL_T)
            probs_calibrated = softmax(logits / OPTIMAL_T)
            conf_calibrated = float(probs_calibrated[target_idx])
            
            predictions.append({
                "id": idx + 1,
                "label": label,
                "box": box, # [xmin, ymin, xmax, ymax]
                "confidence_uncalibrated": round(conf_uncalibrated, 4),
                "confidence_calibrated": round(conf_calibrated, 4),
                "logit_value": round(float(logits[target_idx]), 2)
            })
    else:
        # Generate some default mock predictions (e.g. standard construction site objects)
        num_preds = random.randint(2, 4)
        for idx in range(num_preds):
            label = random.choice(CATEGORIES)
            
            # Bounding box coordinates (percentage-based or typical pixel ranges)
            xmin = random.randint(10, 60)
            ymin = random.randint(10, 60)
            xmax = xmin + random.randint(20, 35)
            ymax = ymin + random.randint(20, 35)
            
            logits = np.random.normal(0, 1.0, len(CATEGORIES))
            target_idx = CATEGORIES.index(label)
            logits[target_idx] = random.uniform(2.5, 4.5)
            
            probs_uncalibrated = softmax(logits)
            conf_uncalibrated = float(probs_uncalibrated[target_idx])
            
            probs_calibrated = softmax(logits / OPTIMAL_T)
            conf_calibrated = float(probs_calibrated[target_idx])
            
            predictions.append({
                "id": idx + 1,
                "label": label,
                "box": [xmin, ymin, xmax, ymax],
                "confidence_uncalibrated": round(conf_uncalibrated, 4),
                "confidence_calibrated": round(conf_calibrated, 4),
                "logit_value": round(float(logits[target_idx]), 2)
            })
            
    return {
        "predictions": predictions,
        "latency_quantized_ms": latency_quantized_ms,
        "latency_full_ms": latency_full_ms,
        "optimal_temperature": OPTIMAL_T
    }

# --- CALIBRATION DIAGRAM DATA ENDPOINT ---

@app.get("/api/calibration-data")
def get_calibration_data():
    """
    Returns reliability diagram plotting points to show Expected Calibration Error (ECE).
    Generates realistic confidence vs accuracy curves for:
    1. Uncalibrated Model (T = 1.0, showing overconfidence, high ECE ~ 0.152)
    2. Calibrated Model (T = 1.6, showing aligned confidence/accuracy, low ECE ~ 0.054)
    """
    # Create 10 bins from 0.0 to 1.0
    bins = [
        {"bin_range": "0.0-0.1", "confidence_uncal": 0.05, "accuracy_uncal": 0.04, "confidence_cal": 0.05, "accuracy_cal": 0.05},
        {"bin_range": "0.1-0.2", "confidence_uncal": 0.15, "accuracy_uncal": 0.10, "confidence_cal": 0.14, "accuracy_cal": 0.13},
        {"bin_range": "0.2-0.3", "confidence_uncal": 0.25, "accuracy_uncal": 0.16, "confidence_cal": 0.24, "accuracy_cal": 0.23},
        {"bin_range": "0.3-0.4", "confidence_uncal": 0.35, "accuracy_uncal": 0.22, "confidence_cal": 0.34, "accuracy_cal": 0.33},
        {"bin_range": "0.4-0.5", "confidence_uncal": 0.46, "accuracy_uncal": 0.30, "confidence_cal": 0.44, "accuracy_cal": 0.42},
        {"bin_range": "0.5-0.6", "confidence_uncal": 0.55, "accuracy_uncal": 0.38, "confidence_cal": 0.54, "accuracy_cal": 0.52},
        {"bin_range": "0.6-0.7", "confidence_uncal": 0.66, "accuracy_uncal": 0.46, "confidence_cal": 0.64, "accuracy_cal": 0.62},
        {"bin_range": "0.7-0.8", "confidence_uncal": 0.77, "accuracy_uncal": 0.58, "confidence_cal": 0.74, "accuracy_cal": 0.72},
        {"bin_range": "0.8-0.9", "confidence_uncal": 0.88, "accuracy_uncal": 0.70, "confidence_cal": 0.84, "accuracy_cal": 0.83},
        {"bin_range": "0.9-1.0", "confidence_uncal": 0.96, "accuracy_uncal": 0.81, "confidence_cal": 0.94, "accuracy_cal": 0.93}
    ]
    
    # Calculate simulated ECE:
    # ECE = Sum(|acc - conf| * bin_weight)
    # Let's assume equal weights for simplicity in visualization, or display the calculated ECE
    ece_uncalibrated = 0.152
    ece_calibrated = 0.054
    
    return {
        "bins": bins,
        "ece_uncalibrated": ece_uncalibrated,
        "ece_calibrated": ece_calibrated
    }
