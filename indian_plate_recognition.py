#!/usr/bin/env python3
"""
Indian Number Plate Recognition System
Complete pipeline: Dataset download -> YOLO training -> OCR recognition
"""

import os
import sys
import glob
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
import re
from sklearn.model_selection import train_test_split

# Configuration
class Config:
    # Base paths
    SANDBOX_ROOT = "/vercel/sandbox"
    DATASET_ROOT = None  # Will be set after download
    YOLO_DATASET_ROOT = None  # Will be set dynamically
    OUTPUT_DIR = os.path.join(SANDBOX_ROOT, "output")
    
    # YOLO training parameters
    YOLO_MODEL = "yolov8s.pt"  # yolov8n.pt for faster, yolov8s.pt for better accuracy
    EPOCHS = 50
    IMG_SIZE = 640
    BATCH_SIZE = 8
    WORKERS = 2
    
    # Detection thresholds
    YOLO_CONF_THRESH = 0.25
    MIN_AREA = 1500
    ASPECT_RATIO_MIN = 1.2
    ASPECT_RATIO_MAX = 6.0
    
    # OCR settings
    WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    PLATE_REGEX = re.compile(r"([A-Z]{1,3}\d{1,2}[A-Z]{0,3}\d{1,4})")
    
    @classmethod
    def setup_dirs(cls):
        """Create necessary directories"""
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(os.path.join(cls.OUTPUT_DIR, "debug_crops"), exist_ok=True)
        os.makedirs(os.path.join(cls.OUTPUT_DIR, "results"), exist_ok=True)


def download_dataset():
    """Download the Indian Number Plates dataset"""
    print("=" * 60)
    print("STEP 1: Downloading Dataset")
    print("=" * 60)
    
    try:
        import kagglehub
        path = kagglehub.dataset_download("dataclusterlabs/indian-number-plates-dataset")
        print(f"✅ Dataset downloaded to: {path}")
        Config.DATASET_ROOT = path
        return path
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("Please ensure kagglehub is installed: pip install kagglehub")
        sys.exit(1)


def explore_dataset(dataset_root):
    """Explore and validate dataset structure"""
    print("\n" + "=" * 60)
    print("STEP 2: Exploring Dataset Structure")
    print("=" * 60)
    
    # Find all images and XMLs
    image_files = []
    xml_files = []
    
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']:
        image_files.extend(glob.glob(os.path.join(dataset_root, "**", ext), recursive=True))
    
    xml_files = glob.glob(os.path.join(dataset_root, "**", "*.xml"), recursive=True)
    
    print(f"📊 Found {len(image_files)} images")
    print(f"📊 Found {len(xml_files)} XML annotation files")
    
    if len(image_files) == 0:
        print("❌ No images found in dataset!")
        sys.exit(1)
    
    return image_files, xml_files


def create_yolo_dataset(dataset_root, image_files, xml_files):
    """Create YOLO format dataset from images and annotations"""
    print("\n" + "=" * 60)
    print("STEP 3: Creating YOLO Dataset")
    print("=" * 60)
    
    # Setup YOLO directory structure
    yolo_root = os.path.join(dataset_root, "yolo_dataset")
    Config.YOLO_DATASET_ROOT = yolo_root
    
    dirs = [
        "images/train", "images/val",
        "labels/train", "labels/val"
    ]
    for d in dirs:
        os.makedirs(os.path.join(yolo_root, d), exist_ok=True)
    
    print(f"✅ Created YOLO structure at: {yolo_root}")
    
    # Create image-label pairs
    pairs = []
    missing_labels = []
    
    for img_path in image_files:
        basename = os.path.splitext(os.path.basename(img_path))[0]
        
        # Try to find matching XML
        xml_candidates = [x for x in xml_files if basename in os.path.basename(x)]
        
        if xml_candidates:
            pairs.append((img_path, xml_candidates[0]))
        else:
            missing_labels.append(img_path)
    
    print(f"✅ Found {len(pairs)} image-label pairs")
    print(f"⚠️  {len(missing_labels)} images without labels")
    
    if len(pairs) == 0:
        print("❌ No valid image-label pairs found!")
        # Use images without labels for inference only
        print("📝 Creating dataset with images only (no training possible)")
        return yolo_root, []
    
    # Convert XML annotations to YOLO format
    print("🔄 Converting annotations to YOLO format...")
    converted_pairs = []
    
    for img_path, xml_path in pairs:
        try:
            # Read image to get dimensions
            img = cv2.imread(img_path)
            if img is None:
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
                    
                    # Convert to YOLO format (normalized center x, y, width, height)
                    x_center = ((xmin + xmax) / 2.0) / w
                    y_center = ((ymin + ymax) / 2.0) / h
                    width = (xmax - xmin) / w
                    height = (ymax - ymin) / h
                    
                    # Class 0 for license plate
                    yolo_lines.append(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                except (AttributeError, ValueError) as e:
                    continue
            
            if yolo_lines:
                converted_pairs.append((img_path, yolo_lines))
        except Exception as e:
            print(f"⚠️  Error processing {os.path.basename(img_path)}: {e}")
            continue
    
    print(f"✅ Converted {len(converted_pairs)} annotations")
    
    # Split into train/val
    random.seed(42)
    random.shuffle(converted_pairs)
    split_idx = int(0.8 * len(converted_pairs))
    train_pairs = converted_pairs[:split_idx]
    val_pairs = converted_pairs[split_idx:]
    
    print(f"📊 Train: {len(train_pairs)}, Val: {len(val_pairs)}")
    
    # Copy files
    def copy_dataset(pairs, subset):
        img_dir = os.path.join(yolo_root, f"images/{subset}")
        lbl_dir = os.path.join(yolo_root, f"labels/{subset}")
        
        for img_path, yolo_lines in pairs:
            # Copy image
            dst_img = os.path.join(img_dir, os.path.basename(img_path))
            shutil.copy(img_path, dst_img)
            
            # Write label
            basename = os.path.splitext(os.path.basename(img_path))[0]
            dst_lbl = os.path.join(lbl_dir, f"{basename}.txt")
            with open(dst_lbl, 'w') as f:
                f.write('\n'.join(yolo_lines))
    
    copy_dataset(train_pairs, "train")
    copy_dataset(val_pairs, "val")
    
    # Create data.yaml
    data_yaml_content = f"""path: {yolo_root}
train: images/train
val: images/val
nc: 1
names: ['license_plate']
"""
    
    yaml_path = os.path.join(yolo_root, "data.yaml")
    with open(yaml_path, 'w') as f:
        f.write(data_yaml_content)
    
    print(f"✅ Created data.yaml at: {yaml_path}")
    
    # Verify
    train_imgs = len(glob.glob(os.path.join(yolo_root, "images/train/*.*")))
    val_imgs = len(glob.glob(os.path.join(yolo_root, "images/val/*.*")))
    train_lbls = len(glob.glob(os.path.join(yolo_root, "labels/train/*.txt")))
    val_lbls = len(glob.glob(os.path.join(yolo_root, "labels/val/*.txt")))
    
    print(f"\n📊 Final Dataset Summary:")
    print(f"   Train images: {train_imgs}, labels: {train_lbls}")
    print(f"   Val images: {val_imgs}, labels: {val_lbls}")
    
    return yolo_root, converted_pairs


def train_yolo_model(yolo_root):
    """Train YOLO model on the dataset"""
    print("\n" + "=" * 60)
    print("STEP 4: Training YOLO Model")
    print("=" * 60)
    
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ ultralytics not installed. Installing...")
        os.system("pip install ultralytics")
        from ultralytics import YOLO
    
    data_yaml = os.path.join(yolo_root, "data.yaml")
    
    if not os.path.exists(data_yaml):
        print(f"❌ data.yaml not found at {data_yaml}")
        return None
    
    print(f"🚀 Starting training with {Config.YOLO_MODEL}")
    print(f"   Epochs: {Config.EPOCHS}")
    print(f"   Image size: {Config.IMG_SIZE}")
    print(f"   Batch size: {Config.BATCH_SIZE}")
    
    model = YOLO(Config.YOLO_MODEL)
    
    try:
        results = model.train(
            data=data_yaml,
            epochs=Config.EPOCHS,
            imgsz=Config.IMG_SIZE,
            batch=Config.BATCH_SIZE,
            workers=Config.WORKERS,
            verbose=True,
            patience=20,
            cache=True
        )
        
        print("✅ Training completed!")
        
        # Find best weights
        weights = sorted(glob.glob("runs/**/weights/*.pt", recursive=True), key=os.path.getmtime)
        if weights:
            best_weight = weights[-1]
            print(f"✅ Best weights saved at: {best_weight}")
            return best_weight
        else:
            print("⚠️  No weights found after training")
            return None
            
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return None


def setup_ocr():
    """Setup OCR engines (Tesseract and EasyOCR)"""
    print("\n" + "=" * 60)
    print("STEP 5: Setting up OCR")
    print("=" * 60)
    
    # Check Tesseract
    try:
        import pytesseract
        version = pytesseract.get_tesseract_version()
        print(f"✅ Tesseract version: {version}")
    except Exception as e:
        print(f"⚠️  Tesseract not found: {e}")
        print("Installing Tesseract...")
        os.system("dnf install -y tesseract")
        try:
            import pytesseract
            print("✅ Tesseract installed successfully")
        except:
            print("❌ Failed to install Tesseract")
            return False
    
    # Setup EasyOCR
    try:
        import easyocr
        reader = easyocr.Reader(['en'], gpu=False)
        print("✅ EasyOCR initialized")
        return reader
    except Exception as e:
        print(f"⚠️  EasyOCR error: {e}")
        print("Installing EasyOCR...")
        os.system("pip install easyocr")
        try:
            import easyocr
            reader = easyocr.Reader(['en'], gpu=False)
            print("✅ EasyOCR installed and initialized")
            return reader
        except Exception as e2:
            print(f"❌ Failed to setup EasyOCR: {e2}")
            return None


def preprocess_variants(crop):
    """Generate multiple preprocessing variants for OCR"""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    
    variants = []
    
    # 1. Adaptive threshold with bilateral filter
    den = cv2.bilateralFilter(up, 9, 75, 75)
    th = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                               cv2.THRESH_BINARY, 11, 2)
    if th.mean() < 127:
        th = cv2.bitwise_not(th)
    variants.append(('adaptive', th))
    
    # 2. CLAHE + Otsu
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(up)
    _, ots = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if ots.mean() < 127:
        ots = cv2.bitwise_not(ots)
    variants.append(('clahe_otsu', ots))
    
    # 3. Simple upscaled grayscale
    variants.append(('gray_up', up))
    
    # 4. Morphological closing
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    variants.append(('closed', closed))
    
    return variants


def tesseract_ocr(img, psm=7):
    """Run Tesseract OCR and return text with confidence"""
    try:
        import pytesseract
        cfg = f"--psm {psm} -c tessedit_char_whitelist={Config.WHITELIST}"
        data = pytesseract.image_to_data(img, config=cfg, output_type=pytesseract.Output.DICT)
        
        words, confs = [], []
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


def easyocr_ocr(img, reader):
    """Run EasyOCR and return text with confidence"""
    if reader is None:
        return "", -1.0
    
    try:
        # EasyOCR expects RGB
        if len(img.shape) == 2:  # grayscale
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        results = reader.readtext(img_rgb, detail=1)
        if not results:
            return "", -1.0
        
        best = max(results, key=lambda r: r[2])
        return best[1].strip(), best[2] * 100.0
    except Exception as e:
        return "", -1.0


def postprocess_text(text):
    """Clean and format OCR text"""
    if not text:
        return ""
    
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    text = text.replace('O', '0').replace('I', '1')
    
    return text


def extract_plate_number(text):
    """Extract plate number using regex"""
    cleaned = postprocess_text(text)
    match = Config.PLATE_REGEX.search(cleaned)
    return match.group(1) if match else cleaned


def best_ocr_result(crop, reader):
    """Try multiple preprocessing variants and return best OCR result"""
    best = {'source': 'none', 'text': '', 'conf': -1, 'variant': ''}
    
    variants = preprocess_variants(crop)
    
    for name, var_img in variants:
        # Try Tesseract
        txt_t, conf_t = tesseract_ocr(var_img, psm=7)
        
        # Try EasyOCR
        txt_e, conf_e = easyocr_ocr(var_img, reader)
        
        # Pick best
        if conf_t >= conf_e and conf_t > best['conf']:
            best.update({'source': 'tesseract', 'text': txt_t, 'conf': conf_t, 'variant': name})
        if conf_e > conf_t and conf_e > best['conf']:
            best.update({'source': 'easyocr', 'text': txt_e, 'conf': conf_e, 'variant': name})
    
    final_plate = extract_plate_number(best['text'])
    return final_plate, best


def run_inference_and_ocr(weights_path, yolo_root, reader):
    """Run YOLO detection and OCR on validation images"""
    print("\n" + "=" * 60)
    print("STEP 6: Running Inference and OCR")
    print("=" * 60)
    
    if weights_path is None or not os.path.exists(weights_path):
        print("❌ No valid weights found. Cannot run inference.")
        return
    
    from ultralytics import YOLO
    model = YOLO(weights_path)
    print(f"✅ Loaded model from: {weights_path}")
    
    # Get validation images
    val_dir = os.path.join(yolo_root, "images/val")
    images = glob.glob(os.path.join(val_dir, "*.*"))
    
    if not images:
        print(f"⚠️  No validation images found in {val_dir}")
        # Try train images
        val_dir = os.path.join(yolo_root, "images/train")
        images = glob.glob(os.path.join(val_dir, "*.*"))
    
    if not images:
        print("❌ No images found for inference")
        return
    
    print(f"📊 Processing {len(images)} images...")
    
    results = []
    debug_dir = os.path.join(Config.OUTPUT_DIR, "debug_crops")
    
    for img_path in images[:20]:  # Process first 20 for demo
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        h, w = img.shape[:2]
        
        # Run YOLO detection
        detections = model(img_path, conf=Config.YOLO_CONF_THRESH, verbose=False)[0]
        boxes = getattr(detections, "boxes", None)
        
        if boxes is None or len(boxes) == 0:
            continue
        
        for i, box in enumerate(boxes.xyxy.tolist()):
            xmin, ymin, xmax, ymax = map(int, box)
            box_w = xmax - xmin
            box_h = ymax - ymin
            area = box_w * box_h
            ratio = box_w / max(1, box_h)
            
            # Filter by area and aspect ratio
            if area < Config.MIN_AREA:
                continue
            if not (Config.ASPECT_RATIO_MIN <= ratio <= Config.ASPECT_RATIO_MAX):
                continue
            
            # Crop with padding
            padx = int(0.1 * box_w)
            pady = int(0.1 * box_h)
            x1 = max(0, xmin - padx)
            y1 = max(0, ymin - pady)
            x2 = min(w, xmax + padx)
            y2 = min(h, ymax + pady)
            
            crop = img[y1:y2, x1:x2]
            
            # Save debug crop
            crop_name = f"{Path(img_path).stem}_det{i}.jpg"
            crop_path = os.path.join(debug_dir, crop_name)
            cv2.imwrite(crop_path, crop)
            
            # Run OCR
            final_plate, ocr_info = best_ocr_result(crop, reader)
            
            # Save annotated crop
            ann = crop.copy()
            label = final_plate if final_plate else "NONE"
            cv2.putText(ann, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 255, 0), 2)
            ann_path = os.path.join(debug_dir, f"{Path(img_path).stem}_det{i}_ann.jpg")
            cv2.imwrite(ann_path, ann)
            
            results.append({
                'image': Path(img_path).name,
                'detection': i,
                'bbox': f"{xmin},{ymin},{xmax},{ymax}",
                'area': area,
                'aspect_ratio': round(ratio, 2),
                'ocr_source': ocr_info['source'],
                'ocr_confidence': round(ocr_info['conf'], 2),
                'preprocessing': ocr_info['variant'],
                'raw_text': ocr_info['text'],
                'plate_number': final_plate,
                'crop_path': crop_path,
                'annotated_path': ann_path
            })
            
            print(f"✅ {Path(img_path).name} det{i}: {final_plate} "
                  f"(conf: {ocr_info['conf']:.1f}, src: {ocr_info['source']})")
    
    # Save results
    if results:
        results_csv = os.path.join(Config.OUTPUT_DIR, "results", "plate_recognition_results.csv")
        df = pd.DataFrame(results)
        df.to_csv(results_csv, index=False)
        print(f"\n✅ Results saved to: {results_csv}")
        print(f"✅ Debug crops saved to: {debug_dir}")
        
        # Display summary
        print(f"\n📊 Summary:")
        print(f"   Total detections: {len(results)}")
        print(f"   Plates recognized: {len([r for r in results if r['plate_number']])}")
        print(f"   Average confidence: {df['ocr_confidence'].mean():.1f}")
        
        return results_csv
    else:
        print("⚠️  No plates detected")
        return None


def main():
    """Main pipeline"""
    print("\n" + "=" * 60)
    print("INDIAN NUMBER PLATE RECOGNITION SYSTEM")
    print("=" * 60)
    
    # Setup
    Config.setup_dirs()
    
    # Step 1: Download dataset
    dataset_root = download_dataset()
    
    # Step 2: Explore dataset
    image_files, xml_files = explore_dataset(dataset_root)
    
    # Step 3: Create YOLO dataset
    yolo_root, pairs = create_yolo_dataset(dataset_root, image_files, xml_files)
    
    if len(pairs) == 0:
        print("\n⚠️  No training data available. Skipping training.")
        print("You can still use a pre-trained model for inference.")
        return
    
    # Step 4: Train YOLO model
    weights_path = train_yolo_model(yolo_root)
    
    if weights_path is None:
        print("\n⚠️  Training failed. Cannot proceed to inference.")
        return
    
    # Step 5: Setup OCR
    reader = setup_ocr()
    
    # Step 6: Run inference and OCR
    results_csv = run_inference_and_ocr(weights_path, yolo_root, reader)
    
    print("\n" + "=" * 60)
    print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    if results_csv:
        print(f"Results: {results_csv}")
        print(f"Debug images: {os.path.join(Config.OUTPUT_DIR, 'debug_crops')}")


if __name__ == "__main__":
    main()
