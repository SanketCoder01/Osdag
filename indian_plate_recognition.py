#!/usr/bin/env python3
"""
Indian Number Plate Recognition Pipeline
- Downloads dataset from Kaggle
- Prepares YOLO format dataset
- Trains YOLOv8 model
- Performs OCR on detected plates
"""

import os
import sys
import glob
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import re
from sklearn.model_selection import train_test_split

# Check and install required packages
def install_requirements():
    """Install required packages if not present"""
    packages = [
        'ultralytics',
        'opencv-python',
        'easyocr',
        'matplotlib',
        'kagglehub',
        'scikit-learn',
        'pytesseract',
        'pyyaml'
    ]
    
    import subprocess
    for package in packages:
        try:
            __import__(package.replace('-', '_').split('[')[0])
        except ImportError:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Install requirements first
print("Checking and installing requirements...")
install_requirements()

# Now import the packages
import kagglehub
import matplotlib.pyplot as plt
from ultralytics import YOLO
import easyocr
import pytesseract
import yaml

# Configuration
class Config:
    # Dataset paths
    DATASET_ROOT = None  # Will be set after download
    YOLO_ROOT = None
    
    # YOLO training parameters
    YOLO_MODEL = 'yolov8s.pt'  # yolov8s for better accuracy
    EPOCHS = 50
    IMG_SIZE = 640
    BATCH_SIZE = 8
    CONF_THRESHOLD = 0.25
    
    # Detection filtering
    MIN_AREA = 1500
    ASPECT_MIN = 1.2
    ASPECT_MAX = 6.0
    
    # OCR settings
    WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    PLATE_REGEX = re.compile(r"([A-Z]{1,3}\d{1,2}[A-Z]{0,3}\d{1,4})")
    
    # Output directories
    OUTPUT_DIR = "output"
    OCR_RESULTS_DIR = "ocr_results"


def download_dataset():
    """Download the Indian Number Plates dataset from Kaggle"""
    print("\n" + "="*60)
    print("STEP 1: Downloading Dataset")
    print("="*60)
    
    try:
        path = kagglehub.dataset_download("dataclusterlabs/indian-number-plates-dataset")
        print(f"✓ Dataset downloaded to: {path}")
        Config.DATASET_ROOT = path
        return path
    except Exception as e:
        print(f"✗ Error downloading dataset: {e}")
        print("Please ensure you have kaggle credentials configured.")
        sys.exit(1)


def explore_dataset(dataset_root):
    """Explore and understand dataset structure"""
    print("\n" + "="*60)
    print("STEP 2: Exploring Dataset Structure")
    print("="*60)
    
    # Find all images and XMLs
    images = []
    xmls = []
    
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']:
        images.extend(glob.glob(os.path.join(dataset_root, "**", ext), recursive=True))
    
    xmls = glob.glob(os.path.join(dataset_root, "**", "*.xml"), recursive=True)
    
    print(f"✓ Found {len(images)} images")
    print(f"✓ Found {len(xmls)} XML annotation files")
    
    return images, xmls


def find_matching_pairs(images, xmls):
    """Match images with their XML annotations"""
    print("\n" + "="*60)
    print("STEP 3: Matching Images with Annotations")
    print("="*60)
    
    pairs = []
    unmatched_images = []
    
    for img_path in images:
        basename = os.path.splitext(os.path.basename(img_path))[0]
        
        # Find matching XML
        xml_match = None
        for xml_path in xmls:
            xml_basename = os.path.splitext(os.path.basename(xml_path))[0]
            if xml_basename == basename or basename in xml_basename or xml_basename in basename:
                xml_match = xml_path
                break
        
        if xml_match:
            pairs.append((img_path, xml_match))
        else:
            unmatched_images.append(img_path)
    
    print(f"✓ Matched {len(pairs)} image-annotation pairs")
    print(f"✓ {len(unmatched_images)} images without annotations")
    
    return pairs


def voc_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    """Convert Pascal VOC bbox to YOLO format"""
    x_center = (xmin + xmax) / 2.0 / img_w
    y_center = (ymin + ymax) / 2.0 / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return x_center, y_center, width, height


def create_yolo_labels(pairs, output_dir):
    """Convert XML annotations to YOLO format"""
    print("\n" + "="*60)
    print("STEP 4: Converting Annotations to YOLO Format")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    valid_pairs = []
    skipped = 0
    
    for img_path, xml_path in pairs:
        try:
            # Read image to get dimensions
            img = cv2.imread(img_path)
            if img is None:
                skipped += 1
                continue
            
            h, w = img.shape[:2]
            
            # Parse XML
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            yolo_lines = []
            for obj in root.findall('object'):
                bbox = obj.find('bndbox')
                if bbox is None:
                    continue
                
                try:
                    xmin = float(bbox.find('xmin').text)
                    ymin = float(bbox.find('ymin').text)
                    xmax = float(bbox.find('xmax').text)
                    ymax = float(bbox.find('ymax').text)
                    
                    # Convert to YOLO format
                    x, y, bw, bh = voc_to_yolo(xmin, ymin, xmax, ymax, w, h)
                    
                    # Class 0 for license plate
                    yolo_lines.append(f"0 {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
                except (AttributeError, ValueError) as e:
                    continue
            
            if yolo_lines:
                # Save YOLO label file
                basename = os.path.splitext(os.path.basename(img_path))[0]
                label_path = os.path.join(output_dir, f"{basename}.txt")
                
                with open(label_path, 'w') as f:
                    f.write('\n'.join(yolo_lines))
                
                valid_pairs.append((img_path, label_path))
        
        except Exception as e:
            skipped += 1
            continue
    
    print(f"✓ Created {len(valid_pairs)} YOLO label files")
    print(f"✓ Skipped {skipped} invalid pairs")
    
    return valid_pairs


def create_yolo_dataset(valid_pairs, output_root):
    """Create YOLO dataset structure with train/val split"""
    print("\n" + "="*60)
    print("STEP 5: Creating YOLO Dataset Structure")
    print("="*60)
    
    # Create directory structure
    dirs = [
        "images/train", "images/val",
        "labels/train", "labels/val"
    ]
    
    for d in dirs:
        os.makedirs(os.path.join(output_root, d), exist_ok=True)
    
    # Split dataset (80% train, 20% val)
    random.seed(42)
    random.shuffle(valid_pairs)
    split_idx = int(0.8 * len(valid_pairs))
    
    train_pairs = valid_pairs[:split_idx]
    val_pairs = valid_pairs[split_idx:]
    
    print(f"✓ Train set: {len(train_pairs)} samples")
    print(f"✓ Validation set: {len(val_pairs)} samples")
    
    # Copy files
    def copy_pairs(pairs, subset):
        for img_path, label_path in pairs:
            # Copy image
            img_dst = os.path.join(output_root, f"images/{subset}", os.path.basename(img_path))
            shutil.copy2(img_path, img_dst)
            
            # Copy label
            label_dst = os.path.join(output_root, f"labels/{subset}", os.path.basename(label_path))
            shutil.copy2(label_path, label_dst)
    
    copy_pairs(train_pairs, "train")
    copy_pairs(val_pairs, "val")
    
    # Create data.yaml
    data_yaml = {
        'path': os.path.abspath(output_root),
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'license_plate'},
        'nc': 1
    }
    
    yaml_path = os.path.join(output_root, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"✓ Created data.yaml at {yaml_path}")
    
    return yaml_path


def train_yolo_model(data_yaml_path):
    """Train YOLOv8 model on the dataset"""
    print("\n" + "="*60)
    print("STEP 6: Training YOLO Model")
    print("="*60)
    
    try:
        model = YOLO(Config.YOLO_MODEL)
        
        print(f"Training with {Config.YOLO_MODEL} for {Config.EPOCHS} epochs...")
        
        results = model.train(
            data=data_yaml_path,
            epochs=Config.EPOCHS,
            imgsz=Config.IMG_SIZE,
            batch=Config.BATCH_SIZE,
            workers=2,
            optimizer='SGD',
            lr0=0.01,
            augment=True,
            patience=20,
            verbose=True,
            project='runs/train',
            name='indian_plates'
        )
        
        print("✓ Training completed!")
        
        # Find the best weights
        weights_path = sorted(
            glob.glob("runs/train/**/weights/best.pt", recursive=True),
            key=os.path.getmtime
        )[-1]
        
        print(f"✓ Best weights saved at: {weights_path}")
        
        return weights_path
    
    except Exception as e:
        print(f"✗ Training error: {e}")
        return None


def validate_model(weights_path):
    """Validate the trained model"""
    print("\n" + "="*60)
    print("STEP 7: Validating Model")
    print("="*60)
    
    try:
        model = YOLO(weights_path)
        metrics = model.val()
        
        print(f"✓ Validation completed")
        print(f"  mAP50: {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        
        return model
    
    except Exception as e:
        print(f"✗ Validation error: {e}")
        return None


# OCR Pipeline Functions

def postclean(text):
    """Clean OCR output"""
    if not text:
        return ""
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    text = text.replace('O', '0').replace('I', '1')
    return text


def preprocess_for_ocr(crop):
    """Preprocess cropped plate image for better OCR"""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    
    # Upscale
    upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    
    # Denoise
    denoised = cv2.bilateralFilter(upscaled, 9, 75, 75)
    
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    
    # Ensure dark text on light background
    if thresh.mean() < 127:
        thresh = cv2.bitwise_not(thresh)
    
    return thresh


def ocr_with_tesseract(img):
    """Perform OCR using Tesseract"""
    config = f"--psm 7 -c tessedit_char_whitelist={Config.WHITELIST}"
    
    try:
        data = pytesseract.image_to_data(
            img, config=config,
            output_type=pytesseract.Output.DICT
        )
        
        words = []
        confs = []
        
        for txt, conf in zip(data.get('text', []), data.get('conf', [])):
            if txt and txt.strip() and conf != '-1':
                words.append(txt.strip())
                try:
                    confs.append(float(conf))
                except:
                    pass
        
        text = " ".join(words).strip()
        mean_conf = float(np.mean(confs)) if confs else -1.0
        
        return text, mean_conf
    
    except Exception as e:
        return "", -1.0


def ocr_with_easyocr(img, reader):
    """Perform OCR using EasyOCR"""
    try:
        # Convert to RGB if grayscale
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        results = reader.readtext(img, detail=1)
        
        if not results:
            return "", -1.0
        
        # Get best result by confidence
        best = max(results, key=lambda r: r[2])
        return best[1].strip(), best[2] * 100.0
    
    except Exception as e:
        return "", -1.0


def extract_plate_text(crop, reader):
    """Extract text from plate crop using multiple OCR methods"""
    # Preprocess
    preprocessed = preprocess_for_ocr(crop)
    
    # Try Tesseract
    tess_text, tess_conf = ocr_with_tesseract(preprocessed)
    
    # Try EasyOCR
    easy_text, easy_conf = ocr_with_easyocr(crop, reader)
    
    # Choose best result
    if tess_conf >= easy_conf and tess_conf > 0:
        raw_text = tess_text
        confidence = tess_conf
        source = 'tesseract'
    elif easy_conf > 0:
        raw_text = easy_text
        confidence = easy_conf
        source = 'easyocr'
    else:
        raw_text = ""
        confidence = -1.0
        source = 'none'
    
    # Clean and extract plate number
    cleaned = postclean(raw_text)
    match = Config.PLATE_REGEX.search(cleaned)
    final_plate = match.group(1) if match else cleaned
    
    return final_plate, raw_text, confidence, source


def run_ocr_pipeline(model, val_images_dir, output_dir):
    """Run complete OCR pipeline on validation images"""
    print("\n" + "="*60)
    print("STEP 8: Running OCR Pipeline")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize EasyOCR reader
    print("Initializing EasyOCR reader...")
    reader = easyocr.Reader(['en'], gpu=False)
    
    # Get validation images
    images = glob.glob(os.path.join(val_images_dir, "*.*"))
    print(f"Processing {len(images)} validation images...")
    
    results = []
    
    for idx, img_path in enumerate(images[:20]):  # Process first 20 for demo
        print(f"\nProcessing {idx+1}/{min(20, len(images))}: {os.path.basename(img_path)}")
        
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        h, w = img.shape[:2]
        
        # Run detection
        detections = model(img_path, conf=Config.CONF_THRESHOLD, verbose=False)[0]
        boxes = getattr(detections, 'boxes', None)
        
        if boxes is None or len(boxes) == 0:
            print("  No plates detected")
            continue
        
        # Process each detection
        for det_idx, box in enumerate(boxes.xyxy.tolist()):
            xmin, ymin, xmax, ymax = map(int, box)
            
            box_w = xmax - xmin
            box_h = ymax - ymin
            area = box_w * box_h
            ratio = box_w / max(1, box_h)
            
            # Filter by area and aspect ratio
            if area < Config.MIN_AREA:
                continue
            
            if not (Config.ASPECT_MIN <= ratio <= Config.ASPECT_MAX):
                continue
            
            # Crop with padding
            pad_x = int(0.05 * box_w)
            pad_y = int(0.05 * box_h)
            x1 = max(0, xmin - pad_x)
            y1 = max(0, ymin - pad_y)
            x2 = min(w, xmax + pad_x)
            y2 = min(h, ymax + pad_y)
            
            crop = img[y1:y2, x1:x2]
            
            # Save crop
            crop_path = os.path.join(
                output_dir,
                f"crop_{os.path.splitext(os.path.basename(img_path))[0]}_det{det_idx}.jpg"
            )
            cv2.imwrite(crop_path, crop)
            
            # Extract text
            plate_text, raw_text, confidence, source = extract_plate_text(crop, reader)
            
            print(f"  Detection {det_idx}: {plate_text} (conf: {confidence:.1f}, source: {source})")
            
            # Save annotated image
            ann = crop.copy()
            cv2.putText(
                ann, plate_text or "NONE",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )
            ann_path = crop_path.replace('.jpg', '_ann.jpg')
            cv2.imwrite(ann_path, ann)
            
            results.append({
                'image': os.path.basename(img_path),
                'detection': det_idx,
                'bbox': f"{xmin},{ymin},{xmax},{ymax}",
                'area': area,
                'aspect_ratio': ratio,
                'plate_number': plate_text,
                'raw_text': raw_text,
                'confidence': confidence,
                'ocr_source': source,
                'crop_path': crop_path,
                'annotated_path': ann_path
            })
    
    # Save results to CSV
    if results:
        csv_path = os.path.join(output_dir, 'ocr_results.csv')
        df = pd.DataFrame(results)
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Saved {len(results)} results to {csv_path}")
        
        # Display summary
        print("\n" + "="*60)
        print("OCR Results Summary")
        print("="*60)
        print(df[['image', 'plate_number', 'confidence', 'ocr_source']].to_string(index=False))
        
        # Show sample result
        if len(results) > 0:
            sample = results[0]
            img_show = cv2.imread(sample['annotated_path'])
            if img_show is not None:
                plt.figure(figsize=(8, 4))
                plt.imshow(cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB))
                plt.axis('off')
                plt.title(f"Sample Result: {sample['plate_number']}")
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'sample_result.png'), dpi=150, bbox_inches='tight')
                print(f"✓ Sample result saved to {os.path.join(output_dir, 'sample_result.png')}")
    else:
        print("\n✗ No plates detected in validation images")
    
    return results


def main():
    """Main pipeline execution"""
    print("\n" + "="*60)
    print("Indian Number Plate Recognition Pipeline")
    print("="*60)
    
    # Step 1: Download dataset
    dataset_root = download_dataset()
    
    # Step 2: Explore dataset
    images, xmls = explore_dataset(dataset_root)
    
    if len(images) == 0 or len(xmls) == 0:
        print("\n✗ No images or annotations found in dataset!")
        return
    
    # Step 3: Match pairs
    pairs = find_matching_pairs(images, xmls)
    
    if len(pairs) == 0:
        print("\n✗ No matching image-annotation pairs found!")
        return
    
    # Step 4: Create YOLO labels
    labels_dir = os.path.join(Config.OUTPUT_DIR, "yolo_labels")
    valid_pairs = create_yolo_labels(pairs, labels_dir)
    
    if len(valid_pairs) == 0:
        print("\n✗ No valid pairs after label conversion!")
        return
    
    # Step 5: Create YOLO dataset
    yolo_root = os.path.join(Config.OUTPUT_DIR, "yolo_dataset")
    Config.YOLO_ROOT = yolo_root
    data_yaml_path = create_yolo_dataset(valid_pairs, yolo_root)
    
    # Step 6: Train model
    weights_path = train_yolo_model(data_yaml_path)
    
    if weights_path is None:
        print("\n✗ Training failed!")
        return
    
    # Step 7: Validate model
    model = validate_model(weights_path)
    
    if model is None:
        print("\n✗ Validation failed!")
        return
    
    # Step 8: Run OCR pipeline
    val_images_dir = os.path.join(yolo_root, "images", "val")
    ocr_output_dir = Config.OCR_RESULTS_DIR
    results = run_ocr_pipeline(model, val_images_dir, ocr_output_dir)
    
    print("\n" + "="*60)
    print("Pipeline Completed Successfully!")
    print("="*60)
    print(f"✓ Model weights: {weights_path}")
    print(f"✓ OCR results: {ocr_output_dir}")
    print(f"✓ Total plates recognized: {len(results)}")


if __name__ == "__main__":
    main()
