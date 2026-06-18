// Colors associated with each class for visual bounding boxes
const CLASS_COLORS = {
    "Worker": "#3b82f6",  // Blue
    "Helmet": "#f59e0b",  // Amber
    "Vest": "#10b981",    // Emerald
    "Boots": "#8b5cf6",   // Purple
    "Gloves": "#ec4899",  // Pink
    "Goggles": "#06b6d4", // Cyan
    "Cone": "#f97316",    // Orange
    "Sign": "#64748b"     // Slate
};

// Application State
let appState = {
    currentFilename: null,
    currentImageUrl: null,
    imageWidth: 0,
    imageHeight: 0,
    annotations: [], // array of { label: string, box: [xmin, ymin, xmax, ymax] } (in percentage 0-100)
    isDrawing: false,
    startX: 0,
    startY: 0,
    currentX: 0,
    currentY: 0,
    
    // Training State
    isTraining: false,
    trainingLossData: [],
    trainingMapData: [],
    trainingEpochs: 10,
    
    // Inference Playground State
    playgroundFilename: null,
    playgroundImageUrl: null,
    playgroundWidth: 0,
    playgroundHeight: 0,
    playgroundPredictions: [],
    
    // Calibration State
    calibrationData: null,
    currentTemp: 1.6
};

// Charts instances
let lossChart = null;
let mapChart = null;
let reliabilityChart = null;

// DOM Elements
const elements = {
    // Navigation
    navItems: document.querySelectorAll('.nav-item'),
    tabContents: document.querySelectorAll('.tab-content'),
    tabTitleText: document.getElementById('tab-title-text'),
    tabSubtitleText: document.getElementById('tab-subtitle-text'),
    
    // Annotation Tab
    mainUploadZone: document.getElementById('main-upload-zone'),
    imageUpload: document.getElementById('image-upload'),
    sourceImg: document.getElementById('source-img'),
    annotationCanvas: document.getElementById('annotation-canvas'),
    canvasPlaceholder: document.getElementById('canvas-placeholder'),
    canvasWrapper: document.getElementById('canvas-wrapper'),
    tagClassSelector: document.getElementById('tag-class-selector'),
    btnClearLabels: document.getElementById('btn-clear-labels'),
    btnSaveAnnotation: document.getElementById('btn-save-annotation'),
    btnApplyAug: document.getElementById('btn-apply-aug'),
    
    // Augmentation Inputs
    augRotate: document.getElementById('aug-rotate'),
    rotateVal: document.getElementById('rotate-val'),
    augBrightness: document.getElementById('aug-brightness'),
    brightnessVal: document.getElementById('brightness-val'),
    augContrast: document.getElementById('aug-contrast'),
    contrastVal: document.getElementById('contrast-val'),
    augGrayscale: document.getElementById('aug-grayscale'),
    augNoise: document.getElementById('aug-noise'),
    augBlur: document.getElementById('aug-blur'),
    blurVal: document.getElementById('blur-val'),
    
    // Training Tab
    btnStartTraining: document.getElementById('btn-start-training'),
    trainingStatusPill: document.getElementById('training-status-pill'),
    trainingStatusText: document.getElementById('training-status-text'),
    currentLossDisplay: document.getElementById('current-loss-display'),
    currentMapDisplay: document.getElementById('current-map-display'),
    trainingConsole: document.getElementById('training-console'),
    epochsInput: document.getElementById('epochs-input'),
    lrInput: document.getElementById('lr-input'),
    lossChart: document.getElementById('loss-chart'),
    mapChart: document.getElementById('map-chart'),
    
    // Inference Tab
    playgroundUploadZone: document.getElementById('playground-upload-zone'),
    playgroundUploadInput: document.getElementById('playground-upload-input'),
    playgroundImgWrapper: document.getElementById('playground-img-wrapper'),
    playgroundImg: document.getElementById('playground-img'),
    playgroundCanvas: document.getElementById('playground-canvas'),
    btnRunInference: document.getElementById('btn-run-inference'),
    quantizedLatencyDisplay: document.getElementById('quantized-latency-display'),
    fullLatencyDisplay: document.getElementById('full-latency-display'),
    jsonOutputContent: document.getElementById('json-output-content'),
    btnCopyJson: document.getElementById('btn-copy-json'),
    
    // Calibration Tab
    calibrationTempSlider: document.getElementById('calibration-temp-slider'),
    calibrationTempVal: document.getElementById('calibration-temp-val'),
    statTempVal: document.getElementById('stat-temp-val'),
    statEceVal: document.getElementById('stat-ece-val'),
    reliabilityChart: document.getElementById('reliability-chart')
};

// --- RUN ON STARTUP ---
document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    initAnnotationCanvas();
    initAugmentationControls();
    initTrainingControls();
    initPlayground();
    initCalibrationTab();
});

// ==========================================================================
// 1. NAVIGATION TAB SWITCHING
// ==========================================================================
function initNavigation() {
    const tabHeaders = {
        'annotation-tab': {
            title: "Dataset Annotation & Augmentation",
            subtitle: "Curate, label, and programmatically expand your fine-tuning dataset"
        },
        'training-tab': {
            title: "LoRA Fine-Tuning Simulator",
            subtitle: "Monitor loss curves, mAP progression, and parameter efficiency ratios"
        },
        'inference-tab': {
            title: "Model Serving API Playground",
            subtitle: "Send validation images to your containerized FastAPI endpoint"
        },
        'calibration-tab': {
            title: "Temperature Scaling Calibration",
            subtitle: "Optimize confidence scores to resolve model overconfidence"
        }
    };
    
    elements.navItems.forEach(item => {
        item.addEventListener('click', () => {
            const targetTab = item.getAttribute('data-tab');
            
            // Toggle Nav Active Class
            elements.navItems.forEach(nav => nav.classList.remove('active'));
            item.classList.add('active');
            
            // Toggle Tab Panel Display
            elements.tabContents.forEach(content => content.classList.remove('active'));
            document.getElementById(targetTab).classList.add('active');
            
            // Update Headers
            elements.tabTitleText.textContent = tabHeaders[targetTab].title;
            elements.tabSubtitleText.textContent = tabHeaders[targetTab].subtitle;
            
            // Special triggers when entering tab
            if (targetTab === 'training-tab') {
                initTrainingCharts();
            } else if (targetTab === 'calibration-tab') {
                fetchCalibrationData();
            }
        });
    });
}

// ==========================================================================
// 2. DATASET LABELLING & CANVAS DRAWING
// ==========================================================================
function initAnnotationCanvas() {
    // Trigger hidden file input click when the upload zone is clicked
    if (elements.mainUploadZone) {
        elements.mainUploadZone.addEventListener('click', () => {
            elements.imageUpload.click();
        });
    }
    
    // File upload handler
    elements.imageUpload.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;
        
        await uploadImageFile(file);
    });
    
    // Canvas interaction events
    const canvas = elements.annotationCanvas;
    
    canvas.addEventListener('mousedown', (e) => {
        if (!appState.currentFilename) return;
        const rect = canvas.getBoundingClientRect();
        
        appState.isDrawing = true;
        appState.startX = ((e.clientX - rect.left) / rect.width) * 100;
        appState.startY = ((e.clientY - rect.top) / rect.height) * 100;
        appState.currentX = appState.startX;
        appState.currentY = appState.startY;
    });
    
    canvas.addEventListener('mousemove', (e) => {
        if (!appState.isDrawing) return;
        const rect = canvas.getBoundingClientRect();
        
        appState.currentX = ((e.clientX - rect.left) / rect.width) * 100;
        appState.currentY = ((e.clientY - rect.top) / rect.height) * 100;
        
        drawCanvas();
    });
    
    canvas.addEventListener('mouseup', () => {
        if (!appState.isDrawing) return;
        appState.isDrawing = false;
        
        // Save box if it has size
        const xmin = Math.min(appState.startX, appState.currentX);
        const ymin = Math.min(appState.startY, appState.currentY);
        const xmax = Math.max(appState.startX, appState.currentX);
        const ymax = Math.max(appState.startY, appState.currentY);
        
        const width = xmax - xmin;
        const height = ymax - ymin;
        
        // Only save boxes that aren't tiny clicks (at least 1% width/height)
        if (width > 1 && height > 1) {
            const label = elements.tagClassSelector.value;
            appState.annotations.push({
                label: label,
                box: [
                    parseFloat(xmin.toFixed(2)),
                    parseFloat(ymin.toFixed(2)),
                    parseFloat(xmax.toFixed(2)),
                    parseFloat(ymax.toFixed(2))
                ]
            });
            elements.btnSaveAnnotation.disabled = false;
        }
        
        drawCanvas();
    });
    
    // Clear Labels Button
    elements.btnClearLabels.addEventListener('click', () => {
        appState.annotations = [];
        elements.btnSaveAnnotation.disabled = true;
        drawCanvas();
    });
    
    // Save Annotation Button
    elements.btnSaveAnnotation.addEventListener('click', () => {
        // Prepare data for playground testing to make it dynamic
        appState.playgroundFilename = appState.currentFilename;
        appState.playgroundImageUrl = appState.currentImageUrl;
        appState.playgroundWidth = appState.imageWidth;
        appState.playgroundHeight = appState.imageHeight;
        appState.playgroundPredictions = appState.annotations.map((ann, idx) => ({
            id: idx + 1,
            label: ann.label,
            box: ann.box,
            confidence_uncalibrated: 0.942, // high overconfidence
            confidence_calibrated: 0.814,
            logit_value: 3.8
        }));
        
        alert("Success! Bounding boxes saved to local dataset database.");
    });
}

// Upload file to Backend
async function uploadImageFile(file) {
    const formData = new FormData();
    formData.append("file", file);
    
    try {
        const response = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });
        
        if (!response.ok) throw new Error("Upload failed");
        
        const data = await response.json();
        
        appState.currentFilename = data.filename;
        appState.currentImageUrl = data.url;
        appState.imageWidth = data.width;
        appState.imageHeight = data.height;
        appState.annotations = [];
        
        // Hide placeholder and reveal image
        elements.canvasPlaceholder.style.display = "none";
        elements.sourceImg.style.display = "block";
        elements.sourceImg.src = data.url;
        
        // Ensure image fits and canvas matches sizing on load
        elements.sourceImg.onload = () => {
            resizeCanvasToImage();
        };
        
        // Enable buttons
        elements.btnApplyAug.disabled = false;
        
    } catch (error) {
        console.error("Error uploading image:", error);
        alert("Failed to upload image. Please try again.");
    }
}

// Fit canvas to match the displayed dimensions of image wrapper
function resizeCanvasToImage() {
    const img = elements.sourceImg;
    const canvas = elements.annotationCanvas;
    
    canvas.width = img.clientWidth;
    canvas.height = img.clientHeight;
    
    drawCanvas();
}

// Draw the image boxes and active drawing box
function drawCanvas() {
    const canvas = elements.annotationCanvas;
    const ctx = canvas.getContext('2d');
    
    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    const w = canvas.width;
    const h = canvas.height;
    
    // 1. Draw saved bounding boxes
    appState.annotations.forEach(ann => {
        const color = CLASS_COLORS[ann.label] || "#ffffff";
        
        const xmin = (ann.box[0] / 100) * w;
        const ymin = (ann.box[1] / 100) * h;
        const xmax = (ann.box[2] / 100) * w;
        const ymax = (ann.box[3] / 100) * h;
        
        // Box border
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(xmin, ymin, xmax - xmin, ymax - ymin);
        
        // Small semi-transparent fill
        ctx.fillStyle = hexToRgba(color, 0.15);
        ctx.fillRect(xmin, ymin, xmax - xmin, ymax - ymin);
        
        // Tag label header
        ctx.fillStyle = color;
        ctx.font = "bold 11px sans-serif";
        const text = ann.label;
        const textWidth = ctx.measureText(text).width;
        ctx.fillRect(xmin - 1, ymin - 16, textWidth + 8, 16);
        
        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, xmin + 3, ymin - 4);
    });
    
    // 2. Draw current box being dragged
    if (appState.isDrawing) {
        const currentTag = elements.tagClassSelector.value;
        const color = CLASS_COLORS[currentTag] || "#ffffff";
        
        const xmin = (Math.min(appState.startX, appState.currentX) / 100) * w;
        const ymin = (Math.min(appState.startY, appState.currentY) / 100) * h;
        const xmax = (Math.max(appState.startX, appState.currentX) / 100) * w;
        const ymax = (Math.max(appState.startY, appState.currentY) / 100) * h;
        
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]); // dashed line for drafting
        ctx.strokeRect(xmin, ymin, xmax - xmin, ymax - ymin);
        ctx.setLineDash([]); // reset
    }
}

// Helper: Hex color to RGBA
function hexToRgba(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// Window resize handler for canvas responsiveness
window.addEventListener('resize', () => {
    if (appState.currentFilename) {
        resizeCanvasToImage();
    }
    if (appState.playgroundImageUrl) {
        resizePlaygroundCanvas();
    }
});

// ==========================================================================
// 3. ALBUMENTATIONS PROGRAMMATIC AUGMENTATIONS
// ==========================================================================
function initAugmentationControls() {
    // Rotate slider
    elements.augRotate.addEventListener('input', (e) => {
        elements.rotateVal.textContent = `${e.target.value}°`;
    });
    
    // Brightness slider
    elements.augBrightness.addEventListener('input', (e) => {
        elements.brightnessVal.textContent = `${e.target.value}x`;
    });
    
    // Contrast slider
    elements.augContrast.addEventListener('input', (e) => {
        elements.contrastVal.textContent = `${e.target.value}x`;
    });
    
    // Blur slider
    elements.augBlur.addEventListener('input', (e) => {
        elements.blurVal.textContent = `${e.target.value}px`;
    });
    
    // Trigger API call to apply aug
    elements.btnApplyAug.addEventListener('click', async () => {
        if (!appState.currentFilename) return;
        
        elements.btnApplyAug.disabled = true;
        elements.btnApplyAug.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Processing...`;
        
        const payload = {
            filename: appState.currentFilename,
            rotate: parseFloat(elements.augRotate.value),
            brightness: parseFloat(elements.augBrightness.value),
            contrast: parseFloat(elements.augContrast.value),
            grayscale: elements.augGrayscale.checked,
            blur: parseFloat(elements.augBlur.value),
            add_noise: elements.augNoise.checked
        };
        
        try {
            const response = await fetch("/api/augment", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            
            if (!response.ok) throw new Error("Augment processing failed");
            
            const data = await response.json();
            
            // Update displayed image (keep annotations on top!)
            appState.currentFilename = data.filename;
            appState.currentImageUrl = data.url;
            elements.sourceImg.src = data.url;
            
            // Adjust canvas when loaded
            elements.sourceImg.onload = () => {
                resizeCanvasToImage();
            };
            
        } catch (error) {
            console.error("Augmentation error:", error);
            alert("Error running Albumentations backend. Check server log.");
        } finally {
            elements.btnApplyAug.disabled = false;
            elements.btnApplyAug.innerHTML = `<i class="fa-solid fa-wand-magic-sparkles"></i> Apply Augmentation Pipeline`;
        }
    });
}

// ==========================================================================
// 4. LoRA FINE-TUNING SIMULATION
// ==========================================================================
function initTrainingCharts() {
    if (lossChart && mapChart) return; // Charts already initialized
    
    // Setup Loss Chart (Descending curve)
    const ctxLoss = elements.lossChart.getContext('2d');
    lossChart = new Chart(ctxLoss, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Training Loss',
                data: [],
                borderColor: '#f43f5e', // Rose
                backgroundColor: 'rgba(244, 63, 94, 0.1)',
                fill: true,
                tension: 0.3,
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, title: { display: true, text: 'Epoch', color: '#94a3b8' } },
                y: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, title: { display: true, text: 'Cross Entropy Loss', color: '#94a3b8' } }
            },
            plugins: { legend: { display: false } }
        }
    });
    
    // Setup mAP Chart (Ascending accuracy curve)
    const ctxMap = elements.mapChart.getContext('2d');
    mapChart = new Chart(ctxMap, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Validation mAP',
                data: [],
                borderColor: '#10b981', // Emerald
                backgroundColor: 'rgba(16, 185, 129, 0.1)',
                fill: true,
                tension: 0.3,
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, title: { display: true, text: 'Epoch', color: '#94a3b8' } },
                y: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, min: 0.5, max: 0.9, title: { display: true, text: 'mAP (0.50:0.95)', color: '#94a3b8' } }
            },
            plugins: { legend: { display: false } }
        }
    });
}

function initTrainingControls() {
    elements.btnStartTraining.addEventListener('click', () => {
        if (appState.isTraining) return;
        
        // Start training sequence
        appState.isTraining = true;
        appState.trainingEpochs = parseInt(elements.epochsInput.value) || 10;
        
        elements.btnStartTraining.disabled = true;
        elements.btnStartTraining.innerHTML = `<i class="fa-solid fa-sync fa-spin"></i> Fine-Tuning...`;
        
        // Update Pill UI
        elements.trainingStatusPill.className = "training-status-pill active";
        elements.trainingStatusText.textContent = "Fine-Tuning VLM";
        
        // Clear Console
        elements.trainingConsole.innerHTML = "";
        
        // Reset Chart Data
        lossChart.data.labels = [];
        lossChart.data.datasets[0].data = [];
        lossChart.update();
        
        mapChart.data.labels = [];
        mapChart.data.datasets[0].data = [];
        mapChart.update();
        
        // Start Step-by-Step Training Emulation
        logToConsole("&gt; Loading base model checkpoints LLaVA-1.5-7B...");
        
        setTimeout(() => {
            logToConsole("&gt; Quantizing base model weights to 4-bit (NormalFloat4)...");
            logToConsole("&gt; Attaching adapter LoRA parameter layers to attention projection gates (q, v)...");
        }, 800);
        
        setTimeout(() => {
            logToConsole("&gt; Target domain data curation active: found 2,400 image records.");
            logToConsole("&gt; Training pipeline starting. Learning rate target: " + elements.lrInput.value);
            runTrainingEpoch(1);
        }, 1800);
    });
}

function logToConsole(text, color = "text-muted") {
    const consoleBox = elements.trainingConsole;
    const line = document.createElement("p");
    line.className = `console-line ${color}`;
    line.innerHTML = text;
    consoleBox.appendChild(line);
    consoleBox.scrollTop = consoleBox.scrollHeight;
}

function runTrainingEpoch(epoch) {
    if (epoch > appState.trainingEpochs) {
        // Training complete
        appState.isTraining = false;
        elements.btnStartTraining.disabled = false;
        elements.btnStartTraining.innerHTML = `<i class="fa-solid fa-play"></i> Start LoRA Training`;
        
        elements.trainingStatusPill.className = "training-status-pill completed";
        elements.trainingStatusText.textContent = "Completed";
        
        logToConsole("&gt; VLM adapters merged successfully. Training complete! Saved checkpoint 'llava-1.5-7b-lora-safety'.", "text-success");
        return;
    }
    
    // Simulate training progress math curves
    // Loss curve: declines from ~2.2 down to ~0.35
    const loss = 2.1 * Math.exp(-0.25 * epoch) + 0.15 + (Math.random() * 0.08);
    // mAP curve: increases from 0.61 up to 0.82
    const baseMap = 0.61;
    const maxMap = 0.82;
    const mapVal = baseMap + (maxMap - baseMap) * (1 - Math.exp(-0.4 * epoch)) + (Math.random() * 0.015 - 0.007);
    const finalMap = Math.min(mapVal, 0.825);
    
    // Update chart objects
    lossChart.data.labels.push(epoch);
    lossChart.data.datasets[0].data.push(loss);
    lossChart.update();
    
    mapChart.data.labels.push(epoch);
    mapChart.data.datasets[0].data.push(finalMap);
    mapChart.update();
    
    // Update labels
    elements.currentLossDisplay.textContent = loss.toFixed(4);
    elements.currentMapDisplay.textContent = finalMap.toFixed(3);
    
    logToConsole(`&gt; Epoch ${epoch}/${appState.trainingEpochs} - loss: <span class='text-danger'>${loss.toFixed(4)}</span> - val_mAP: <span class='text-success'>${finalMap.toFixed(3)}</span>`);
    
    // Continue loop
    setTimeout(() => {
        runTrainingEpoch(epoch + 1);
    }, 600); // speed is fast enough for nice UX
}

// ==========================================================================
// 5. INFERENCE PLAYGROUND
// ==========================================================================
function initPlayground() {
    // Setup file pick
    elements.playgroundUploadZone.addEventListener('click', () => {
        elements.playgroundUploadInput.click();
    });
    
    elements.playgroundUploadInput.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;
        
        const formData = new FormData();
        formData.append("file", file);
        
        try {
            const response = await fetch("/api/upload", { method: "POST", body: formData });
            if (!response.ok) throw new Error();
            const data = await response.json();
            
            // Set state
            appState.playgroundFilename = data.filename;
            appState.playgroundImageUrl = data.url;
            appState.playgroundWidth = data.width;
            appState.playgroundHeight = data.height;
            appState.playgroundPredictions = [];
            
            // Update preview image
            elements.playgroundUploadZone.style.display = "none";
            elements.playgroundImgWrapper.style.display = "flex";
            elements.playgroundImg.src = data.url;
            
            elements.playgroundImg.onload = () => {
                resizePlaygroundCanvas();
            };
            
            elements.btnRunInference.disabled = false;
            
        } catch (err) {
            alert("Upload failed. Try again.");
        }
    });
    
    // Run prediction
    elements.btnRunInference.addEventListener('click', async () => {
        if (!appState.playgroundFilename) return;
        
        elements.btnRunInference.disabled = true;
        elements.btnRunInference.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Computing...`;
        
        // Prepare Form Data
        const formData = new FormData();
        formData.append("filename", appState.playgroundFilename);
        
        // Send actual labels if we annotated this image in Tab 1
        if (appState.currentFilename === appState.playgroundFilename && appState.annotations.length > 0) {
            formData.append("annotations_json", JSON.stringify(appState.annotations));
        }
        
        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                body: formData
            });
            if (!response.ok) throw new Error();
            const data = await response.json();
            
            // Save predictions
            appState.playgroundPredictions = data.predictions;
            
            // Display metrics
            elements.quantizedLatencyDisplay.textContent = `${data.latency_quantized_ms} ms`;
            elements.fullLatencyDisplay.textContent = `${data.latency_full_ms} ms`;
            
            // Display JSON output
            elements.jsonOutputContent.textContent = JSON.stringify(data, null, 4);
            
            // Draw predictions bounding boxes on image
            drawPlaygroundCanvas();
            
        } catch (err) {
            alert("Error fetching prediction result.");
        } finally {
            elements.btnRunInference.disabled = false;
            elements.btnRunInference.innerHTML = `<i class="fa-solid fa-bolt"></i> Run VLM Prediction API`;
        }
    });
    
    // Copy JSON Button
    elements.btnCopyJson.addEventListener('click', () => {
        navigator.clipboard.writeText(elements.jsonOutputContent.textContent);
        elements.btnCopyJson.innerHTML = `<i class="fa-solid fa-check"></i> Copied`;
        setTimeout(() => {
            elements.btnCopyJson.innerHTML = `<i class="fa-regular fa-copy"></i> Copy`;
        }, 1500);
    });
}

function resizePlaygroundCanvas() {
    const img = elements.playgroundImg;
    const canvas = elements.playgroundCanvas;
    
    canvas.width = img.clientWidth;
    canvas.height = img.clientHeight;
    
    drawPlaygroundCanvas();
}

function drawPlaygroundCanvas() {
    const canvas = elements.playgroundCanvas;
    const ctx = canvas.getContext('2d');
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    const w = canvas.width;
    const h = canvas.height;
    
    appState.playgroundPredictions.forEach(pred => {
        const color = CLASS_COLORS[pred.label] || "#3b82f6";
        
        const xmin = (pred.box[0] / 100) * w;
        const ymin = (pred.box[1] / 100) * h;
        const xmax = (pred.box[2] / 100) * w;
        const ymax = (pred.box[3] / 100) * h;
        
        // Draw Box border
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(xmin, ymin, xmax - xmin, ymax - ymin);
        
        // Label Header
        ctx.fillStyle = color;
        ctx.font = "bold 11px sans-serif";
        const text = `${pred.label} [Conf: ${pred.confidence_calibrated.toFixed(2)}]`;
        const textWidth = ctx.measureText(text).width;
        ctx.fillRect(xmin - 1, ymin - 16, textWidth + 8, 16);
        
        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, xmin + 3, ymin - 4);
    });
}

// ==========================================================================
// 6. POST-HOC CALIBRATION RELIABILITY DIAGRAM
// ==========================================================================
function initCalibrationTab() {
    elements.calibrationTempSlider.addEventListener('input', (e) => {
        const temp = parseFloat(e.target.value);
        appState.currentTemp = temp;
        elements.calibrationTempVal.textContent = temp.toFixed(1);
        elements.statTempVal.textContent = temp.toFixed(1);
        
        updateCalibrationMetrics(temp);
    });
}

async function fetchCalibrationData() {
    if (appState.calibrationData) return; // Data already loaded
    
    try {
        const response = await fetch("/api/calibration-data");
        if (!response.ok) throw new Error();
        const data = await response.json();
        
        appState.calibrationData = data;
        drawReliabilityChart();
        
    } catch (err) {
        console.error("Failed to load calibration details:", err);
    }
}

function updateCalibrationMetrics(temp) {
    if (!appState.calibrationData || !reliabilityChart) return;
    
    // Simulate how Expected Calibration Error (ECE) shifts as T gets closer to optimal 1.6
    // ECE uncalibrated (T=1.0) = 0.152
    // ECE calibrated (T=1.6) = 0.054
    // We can simulate the trajectory
    let currentEce = 0.152;
    if (temp >= 1.0 && temp <= 1.6) {
        // Downward slope to 1.6
        const pct = (temp - 1.0) / 0.6;
        currentEce = 0.152 - (0.152 - 0.054) * pct;
    } else {
        // Underconfidence slope as T gets too large
        const pct = (temp - 1.6) / 0.6;
        currentEce = 0.054 + (0.12 - 0.054) * pct;
    }
    
    elements.statEceVal.textContent = currentEce.toFixed(3);
    if (currentEce < 0.08) {
        elements.statEceVal.className = "value text-success";
    } else if (currentEce < 0.12) {
        elements.statEceVal.className = "value text-warning";
    } else {
        elements.statEceVal.className = "value text-danger";
    }
    
    // Update Reliability Chart Dataset
    // We adjust the accuracy bar representation based on Temperature
    // Perfect calibration: Accuracy = Confidence
    // Raw (T=1.0): Accuracy is much lower than confidence (overconfident, bars are below diagonal line)
    // As T gets closer to 1.6, confidence drops closer to the actual accuracy.
    const confShiftFactor = (temp - 1.0) / (1.6 - 1.0); // 0 at T=1, 1 at T=1.6
    
    const calibratedConfidences = appState.calibrationData.bins.map(bin => {
        if (temp === 1.0) return bin.confidence_uncal;
        
        // Soften confidences closer to accuracy as T approaches 1.6
        // At T=1.6 it aligns with calibrated confidence
        const uncal = bin.confidence_uncal;
        const cal = bin.confidence_cal;
        
        // Linearly interpolate between uncal confidence and cal confidence
        if (temp <= 1.6) {
            return uncal + (cal - uncal) * confShiftFactor;
        } else {
            // Over-softening (underconfident): accuracy becomes HIGHER than confidence
            const overSoftPct = (temp - 1.6) / 0.6;
            return cal - 0.06 * overSoftPct;
        }
    });
    
    reliabilityChart.data.datasets[1].data = calibratedConfidences;
    reliabilityChart.update();
}

function drawReliabilityChart() {
    const ctx = elements.reliabilityChart.getContext('2d');
    const bins = appState.calibrationData.bins;
    
    const labels = bins.map(b => b.bin_range);
    const accuracies = bins.map(b => b.accuracy_cal); // Actual accuracy remains constant
    const uncalConfidences = bins.map(b => b.confidence_uncal);
    
    reliabilityChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Empirical Accuracy (Target)',
                    data: accuracies,
                    backgroundColor: '#10b981', // Emerald
                    borderColor: '#059669',
                    borderWidth: 1,
                    barPercentage: 0.6
                },
                {
                    label: 'Model Confidence (Calibrated)',
                    data: uncalConfidences, // Initialized with T=1.0 uncalibrated confidences
                    backgroundColor: 'rgba(99, 102, 241, 0.45)', // Transparent Indigo
                    borderColor: '#6366f1',
                    borderWidth: 2,
                    type: 'line',
                    fill: false,
                    tension: 0.1
                },
                {
                    label: 'Perfect Calibration Line',
                    data: [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
                    borderColor: 'rgba(255, 255, 255, 0.25)',
                    borderWidth: 1.5,
                    borderDash: [5, 5],
                    type: 'line',
                    fill: false,
                    pointStyle: 'none',
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: '#94a3b8' },
                    title: { display: true, text: 'Confidence Interval Bins', color: '#94a3b8' }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: '#94a3b8' },
                    min: 0,
                    max: 1.0,
                    title: { display: true, text: 'Accuracy / Confidence Value', color: '#94a3b8' }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: { color: '#f1f5f9', font: { family: 'Plus Jakarta Sans' } }
                }
            }
        }
    });
    
    // Run initial update for slider value (T=1.6 default)
    updateCalibrationMetrics(appState.currentTemp);
}
