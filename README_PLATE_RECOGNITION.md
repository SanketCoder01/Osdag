# Indian Number Plate Recognition System

A complete pipeline for detecting and recognizing Indian vehicle license plates using YOLOv8 and OCR.

## Features

- ✅ Automatic dataset download from Kaggle
- ✅ YOLO format dataset creation from Pascal VOC annotations
- ✅ YOLOv8 model training for plate detection
- ✅ Multi-engine OCR (Tesseract + EasyOCR)
- ✅ Multiple preprocessing variants for better accuracy
- ✅ Comprehensive error handling and logging
- ✅ Results export to CSV with debug images

## Fixed Issues from Original Code

1. **Path Inconsistencies**: Unified all paths to work in sandbox environment
2. **Missing Error Handling**: Added try-catch blocks and validation
3. **Fragmented Code**: Consolidated into single working script
4. **OCR Configuration**: Fixed Tesseract and EasyOCR setup
5. **Dataset Structure**: Proper handling of XML annotations
6. **YOLO Format Conversion**: Correct bounding box normalization
7. **Preprocessing**: Multiple variants for robust OCR
8. **Results Export**: Proper CSV generation with all metadata

## Installation

### Option 1: Automated Setup (Recommended)

```bash
chmod +x setup.sh
bash setup.sh
```

### Option 2: Manual Setup

```bash
# Install system dependencies
sudo dnf update -y
sudo dnf install -y tesseract tesseract-langpack-eng python3-devel gcc mesa-libGL

# Install Python packages
pip install -r requirements.txt
```

## Usage

### Full Pipeline

Run the complete pipeline (download → train → recognize):

```bash
python3 indian_plate_recognition.py
```

This will:
1. Download the Indian Number Plates dataset from Kaggle
2. Convert annotations to YOLO format
3. Train a YOLOv8 model
4. Run inference on validation images
5. Perform OCR on detected plates
6. Save results to CSV

### Test Components Only

Test if all dependencies are working:

```bash
python3 test_ocr_only.py
```

This creates a synthetic plate image and tests:
- OpenCV functionality
- Tesseract OCR
- EasyOCR
- Ultralytics YOLO

## Configuration

Edit the `Config` class in `indian_plate_recognition.py`:

```python
class Config:
    # YOLO training parameters
    YOLO_MODEL = "yolov8s.pt"  # yolov8n.pt (faster) or yolov8s.pt (better)
    EPOCHS = 50                 # Training epochs
    IMG_SIZE = 640              # Input image size
    BATCH_SIZE = 8              # Batch size
    
    # Detection thresholds
    YOLO_CONF_THRESH = 0.25     # Confidence threshold
    MIN_AREA = 1500             # Minimum detection area (px²)
    ASPECT_RATIO_MIN = 1.2      # Min width/height ratio
    ASPECT_RATIO_MAX = 6.0      # Max width/height ratio
```

## Output Structure

```
output/
├── debug_crops/              # Cropped plate images
│   ├── image_det0.jpg       # Original crop
│   └── image_det0_ann.jpg   # Annotated with OCR result
└── results/
    └── plate_recognition_results.csv  # Final results
```

## Results CSV Format

| Column | Description |
|--------|-------------|
| image | Source image filename |
| detection | Detection index |
| bbox | Bounding box coordinates (xmin,ymin,xmax,ymax) |
| area | Detection area in pixels² |
| aspect_ratio | Width/height ratio |
| ocr_source | OCR engine used (tesseract/easyocr) |
| ocr_confidence | Confidence score (0-100) |
| preprocessing | Preprocessing variant used |
| raw_text | Raw OCR output |
| plate_number | Extracted plate number |
| crop_path | Path to cropped image |
| annotated_path | Path to annotated image |

## Preprocessing Variants

The system tries multiple preprocessing methods and picks the best result:

1. **Adaptive Threshold**: Bilateral filter + adaptive thresholding
2. **CLAHE + Otsu**: Contrast enhancement + Otsu binarization
3. **Gray Upscale**: Simple 2x upscaling
4. **Morphological Closing**: Gap filling for broken characters

## Indian Plate Format

The system recognizes standard Indian plate formats:
- `MH12AB1234` - State code (2 letters) + District (2 digits) + Series (1-3 letters) + Number (1-4 digits)
- Regex pattern: `[A-Z]{1,3}\d{1,2}[A-Z]{0,3}\d{1,4}`

## Troubleshooting

### Tesseract Not Found

```bash
sudo dnf install -y tesseract tesseract-langpack-eng
```

### EasyOCR Model Download Issues

EasyOCR downloads models on first run (~100MB). Ensure internet connectivity.

### CUDA/GPU Errors

The system is configured to use CPU. For GPU:
```python
reader = easyocr.Reader(['en'], gpu=True)  # Change to True
```

### Low OCR Accuracy

Try adjusting:
- Increase image resolution (change `fx=2.0, fy=2.0` to `fx=3.0, fy=3.0`)
- Adjust confidence threshold
- Add more preprocessing variants
- Use higher quality training images

### Training Fails

- Reduce batch size: `BATCH_SIZE = 4`
- Reduce epochs: `EPOCHS = 30`
- Use smaller model: `YOLO_MODEL = "yolov8n.pt"`

## Requirements

- Python 3.8+
- 4GB+ RAM (8GB recommended for training)
- 2GB+ disk space for models and dataset
- Internet connection for dataset download

## Performance

- **Training**: ~30-60 minutes (50 epochs, CPU)
- **Inference**: ~1-2 seconds per image (CPU)
- **OCR**: ~0.5-1 second per plate (CPU)

## License

This project uses:
- YOLOv8 (AGPL-3.0)
- Tesseract OCR (Apache 2.0)
- EasyOCR (Apache 2.0)

## Credits

- Dataset: [Indian Number Plates Dataset](https://www.kaggle.com/datasets/dataclusterlabs/indian-number-plates-dataset)
- YOLO: [Ultralytics](https://github.com/ultralytics/ultralytics)
- OCR: [Tesseract](https://github.com/tesseract-ocr/tesseract), [EasyOCR](https://github.com/JaidedAI/EasyOCR)
