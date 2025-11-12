# Indian Number Plate Recognition System

A complete end-to-end pipeline for detecting and recognizing Indian vehicle number plates using YOLOv8 and OCR.

## Features

- **Automatic Dataset Download**: Downloads Indian Number Plates dataset from Kaggle
- **Data Preprocessing**: Converts Pascal VOC annotations to YOLO format
- **Model Training**: Trains YOLOv8 model for plate detection
- **OCR Pipeline**: Extracts text from detected plates using Tesseract and EasyOCR
- **Comprehensive Results**: Generates CSV reports and annotated images

## Prerequisites

### System Requirements

1. **Python 3.8+**
2. **Tesseract OCR** (for text recognition)

### Install Tesseract

**On Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr -y
```

**On Amazon Linux 2023:**
```bash
sudo dnf install tesseract -y
```

**On macOS:**
```bash
brew install tesseract
```

**On Windows:**
Download and install from: https://github.com/UB-Mannheim/tesseract/wiki

### Kaggle API Setup

To download the dataset, you need Kaggle API credentials:

1. Go to https://www.kaggle.com/settings
2. Click "Create New API Token"
3. Save the `kaggle.json` file to:
   - Linux/Mac: `~/.kaggle/kaggle.json`
   - Windows: `C:\Users\<Username>\.kaggle\kaggle.json`

4. Set permissions (Linux/Mac):
```bash
chmod 600 ~/.kaggle/kaggle.json
```

## Installation

### Option 1: Automatic Installation (Recommended)

The script will automatically install all Python dependencies when run:

```bash
python3 indian_plate_recognition.py
```

### Option 2: Manual Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run Complete Pipeline

```bash
python3 indian_plate_recognition.py
```

This will:
1. Download the dataset from Kaggle
2. Explore and match images with annotations
3. Convert annotations to YOLO format
4. Create train/val split
5. Train YOLOv8 model (50 epochs)
6. Validate the model
7. Run OCR on validation images
8. Generate results CSV and annotated images

### Expected Output

```
output/
├── yolo_labels/          # Converted YOLO format labels
├── yolo_dataset/         # Complete YOLO dataset
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
│   └── data.yaml
└── runs/
    └── train/
        └── indian_plates/
            └── weights/
                └── best.pt   # Trained model weights

ocr_results/
├── ocr_results.csv       # Recognition results
├── crop_*.jpg            # Detected plate crops
├── crop_*_ann.jpg        # Annotated crops with text
└── sample_result.png     # Sample visualization
```

## Configuration

Edit the `Config` class in `indian_plate_recognition.py` to customize:

```python
class Config:
    # Model selection
    YOLO_MODEL = 'yolov8s.pt'  # Options: yolov8n, yolov8s, yolov8m, yolov8l
    
    # Training parameters
    EPOCHS = 50
    IMG_SIZE = 640
    BATCH_SIZE = 8
    
    # Detection thresholds
    CONF_THRESHOLD = 0.25
    MIN_AREA = 1500
    ASPECT_MIN = 1.2
    ASPECT_MAX = 6.0
```

## Key Improvements Over Original Code

### 1. **Fixed Path Issues**
- Eliminated hardcoded paths like `/kaggle/input/` and `/content/`
- Dynamic path resolution based on actual dataset location
- Proper handling of different directory structures

### 2. **Robust Image-Annotation Matching**
- Flexible matching algorithm that handles various naming conventions
- Validates both image readability and annotation validity
- Skips corrupted or mismatched files gracefully

### 3. **Proper YOLO Dataset Creation**
- Correct conversion from Pascal VOC to YOLO format
- Proper train/val split with file copying
- Valid `data.yaml` with absolute paths

### 4. **Enhanced OCR Pipeline**
- Multi-method OCR (Tesseract + EasyOCR)
- Advanced preprocessing (upscaling, denoising, adaptive thresholding)
- Confidence-based selection of best result
- Regex-based plate number extraction

### 5. **Error Handling**
- Try-catch blocks around critical operations
- Graceful degradation when components fail
- Informative error messages

### 6. **Modular Design**
- Clear separation of concerns
- Reusable functions
- Easy to modify and extend

## Troubleshooting

### Issue: "No module named 'kagglehub'"
**Solution**: The script auto-installs dependencies. If it fails, run:
```bash
pip install kagglehub
```

### Issue: "Kaggle credentials not found"
**Solution**: Set up Kaggle API as described in Prerequisites section.

### Issue: "pytesseract.TesseractNotFoundError"
**Solution**: Install Tesseract OCR system package (see Prerequisites).

### Issue: "CUDA out of memory" during training
**Solution**: Reduce `BATCH_SIZE` in Config class:
```python
BATCH_SIZE = 4  # or even 2
```

### Issue: Low OCR accuracy
**Solutions**:
- Increase training epochs: `EPOCHS = 80`
- Use larger model: `YOLO_MODEL = 'yolov8m.pt'`
- Adjust detection thresholds in Config
- Ensure Tesseract is properly installed

## Performance Tips

1. **Faster Training**: Use `yolov8n.pt` (nano model) for quick experiments
2. **Better Accuracy**: Use `yolov8m.pt` or `yolov8l.pt` for production
3. **GPU Acceleration**: Install CUDA-enabled PyTorch for faster training
4. **Parallel Processing**: Increase `workers` parameter in training

## Results Interpretation

The `ocr_results.csv` contains:
- `image`: Source image filename
- `detection`: Detection index (if multiple plates in one image)
- `bbox`: Bounding box coordinates
- `plate_number`: Recognized plate number
- `confidence`: OCR confidence score (0-100)
- `ocr_source`: Which OCR engine was used (tesseract/easyocr)

## License

This project uses the Indian Number Plates Dataset from Kaggle. Please refer to the dataset's license for usage terms.

## Contributing

Feel free to submit issues and enhancement requests!
