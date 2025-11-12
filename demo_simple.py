#!/usr/bin/env python3
"""
Simple demo of the plate recognition system without full dataset
Creates synthetic plates and demonstrates the OCR pipeline
"""

import os
import cv2
import numpy as np
import pandas as pd
import re
from pathlib import Path

# Configuration
OUTPUT_DIR = "demo_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "plates"), exist_ok=True)

WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PLATE_REGEX = re.compile(r"([A-Z]{1,3}\d{1,2}[A-Z]{0,3}\d{1,4})")


def create_synthetic_plates():
    """Create synthetic Indian license plates for testing"""
    print("=" * 60)
    print("Creating Synthetic License Plates")
    print("=" * 60)
    
    # Sample Indian plate numbers
    plate_numbers = [
        "MH12AB1234",
        "DL3CAF4567",
        "KA01MH2345",
        "TN09BZ8901",
        "GJ05CX6789",
        "UP16DT3456",
        "RJ14EY7890",
        "MP09FZ1234"
    ]
    
    plates = []
    
    for i, plate_text in enumerate(plate_numbers):
        # Create white background
        img = np.ones((120, 340, 3), dtype=np.uint8) * 255
        
        # Add black border
        cv2.rectangle(img, (5, 5), (335, 115), (0, 0, 0), 3)
        
        # Add inner border
        cv2.rectangle(img, (10, 10), (330, 110), (0, 0, 0), 1)
        
        # Add text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.8
        thickness = 4
        
        # Get text size
        (text_width, text_height), _ = cv2.getTextSize(plate_text, font, font_scale, thickness)
        
        # Center text
        x = (340 - text_width) // 2
        y = (120 + text_height) // 2
        
        # Draw text
        cv2.putText(img, plate_text, (x, y), font, font_scale, (0, 0, 0), thickness)
        
        # Add some noise for realism
        noise = np.random.randint(-10, 10, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Save
        filename = f"plate_{i+1}_{plate_text}.jpg"
        filepath = os.path.join(OUTPUT_DIR, "plates", filename)
        cv2.imwrite(filepath, img)
        
        plates.append({
            'filename': filename,
            'filepath': filepath,
            'expected': plate_text,
            'image': img
        })
        
        print(f"✅ Created: {filename}")
    
    return plates


def preprocess_for_ocr(img):
    """Preprocess image for OCR"""
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Upscale 2x
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    
    # Denoise
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    
    # Ensure dark text on light background
    if thresh.mean() < 127:
        thresh = cv2.bitwise_not(thresh)
    
    return thresh


def simple_ocr_tesseract(img):
    """Simple OCR using Tesseract if available"""
    try:
        import pytesseract
        
        # Preprocess
        processed = preprocess_for_ocr(img)
        
        # OCR with whitelist
        config = f"--psm 7 -c tessedit_char_whitelist={WHITELIST}"
        text = pytesseract.image_to_string(processed, config=config)
        
        # Clean
        text = text.strip().replace(" ", "").replace("\n", "")
        
        return text, "tesseract"
    except ImportError:
        return None, None
    except Exception as e:
        print(f"  Tesseract error: {e}")
        return None, None


def simple_ocr_easyocr(img):
    """Simple OCR using EasyOCR if available"""
    try:
        import easyocr
        
        # Initialize reader (cached after first call)
        if not hasattr(simple_ocr_easyocr, 'reader'):
            print("  Initializing EasyOCR (first time only)...")
            simple_ocr_easyocr.reader = easyocr.Reader(['en'], gpu=False)
        
        # Convert to RGB
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # OCR
        results = simple_ocr_easyocr.reader.readtext(rgb, detail=0)
        
        # Combine results
        text = "".join(results).replace(" ", "")
        
        return text, "easyocr"
    except ImportError:
        return None, None
    except Exception as e:
        print(f"  EasyOCR error: {e}")
        return None, None


def manual_ocr(img):
    """Manual character recognition (fallback)"""
    # This is a placeholder - in real scenario, you'd use template matching
    # For demo, we'll just return empty
    return "", "manual"


def postprocess_text(text):
    """Clean OCR output"""
    if not text:
        return ""
    
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    
    # Common OCR corrections
    text = text.replace('O', '0')  # O -> 0
    text = text.replace('I', '1')  # I -> 1
    text = text.replace('S', '5')  # S -> 5 (sometimes)
    
    return text


def extract_plate_number(text):
    """Extract plate number using regex"""
    cleaned = postprocess_text(text)
    match = PLATE_REGEX.search(cleaned)
    return match.group(1) if match else cleaned


def run_ocr_demo(plates):
    """Run OCR on all synthetic plates"""
    print("\n" + "=" * 60)
    print("Running OCR on Synthetic Plates")
    print("=" * 60)
    
    results = []
    
    for plate in plates:
        print(f"\nProcessing: {plate['filename']}")
        print(f"  Expected: {plate['expected']}")
        
        img = plate['image']
        
        # Try Tesseract first
        ocr_text, ocr_source = simple_ocr_tesseract(img)
        
        # Fallback to EasyOCR
        if not ocr_text:
            ocr_text, ocr_source = simple_ocr_easyocr(img)
        
        # Fallback to manual
        if not ocr_text:
            ocr_text, ocr_source = manual_ocr(img)
        
        # Extract plate number
        recognized = extract_plate_number(ocr_text) if ocr_text else ""
        
        # Check accuracy
        is_correct = recognized == plate['expected']
        
        print(f"  Raw OCR: {ocr_text}")
        print(f"  Recognized: {recognized}")
        print(f"  Source: {ocr_source}")
        print(f"  Status: {'✅ CORRECT' if is_correct else '❌ INCORRECT'}")
        
        # Save annotated image
        ann = img.copy()
        label = f"{recognized}" if recognized else "FAILED"
        color = (0, 255, 0) if is_correct else (0, 0, 255)
        cv2.putText(ann, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.8, color, 2)
        
        ann_path = os.path.join(OUTPUT_DIR, f"result_{plate['filename']}")
        cv2.imwrite(ann_path, ann)
        
        results.append({
            'filename': plate['filename'],
            'expected': plate['expected'],
            'raw_ocr': ocr_text,
            'recognized': recognized,
            'ocr_source': ocr_source,
            'correct': is_correct,
            'result_image': ann_path
        })
    
    return results


def generate_report(results):
    """Generate summary report"""
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    df = pd.DataFrame(results)
    
    # Save to CSV
    csv_path = os.path.join(OUTPUT_DIR, "ocr_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Results saved to: {csv_path}")
    
    # Statistics
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    accuracy = (correct / total * 100) if total > 0 else 0
    
    print(f"\n📊 Statistics:")
    print(f"   Total plates: {total}")
    print(f"   Correct: {correct}")
    print(f"   Incorrect: {total - correct}")
    print(f"   Accuracy: {accuracy:.1f}%")
    
    # OCR source breakdown
    sources = df['ocr_source'].value_counts()
    print(f"\n📊 OCR Sources:")
    for source, count in sources.items():
        print(f"   {source}: {count}")
    
    # Show incorrect ones
    incorrect = df[~df['correct']]
    if len(incorrect) > 0:
        print(f"\n❌ Incorrect recognitions:")
        for _, row in incorrect.iterrows():
            print(f"   {row['expected']} -> {row['recognized']} (raw: {row['raw_ocr']})")
    
    return df


def check_dependencies():
    """Check which OCR engines are available"""
    print("=" * 60)
    print("Checking Dependencies")
    print("=" * 60)
    
    deps = {}
    
    # Check OpenCV
    try:
        import cv2
        print(f"✅ OpenCV: {cv2.__version__}")
        deps['opencv'] = True
    except ImportError:
        print("❌ OpenCV: Not installed")
        deps['opencv'] = False
    
    # Check Tesseract
    try:
        import pytesseract
        version = pytesseract.get_tesseract_version()
        print(f"✅ Tesseract: {version}")
        deps['tesseract'] = True
    except:
        print("⚠️  Tesseract: Not available (install with: dnf install tesseract)")
        deps['tesseract'] = False
    
    # Check EasyOCR
    try:
        import easyocr
        print(f"✅ EasyOCR: Available")
        deps['easyocr'] = True
    except ImportError:
        print("⚠️  EasyOCR: Not installed (install with: pip install easyocr)")
        deps['easyocr'] = False
    
    # Check other libraries
    try:
        import numpy, pandas
        print(f"✅ NumPy: {numpy.__version__}")
        print(f"✅ Pandas: {pandas.__version__}")
        deps['core'] = True
    except ImportError:
        print("❌ Core libraries missing")
        deps['core'] = False
    
    if not deps.get('tesseract') and not deps.get('easyocr'):
        print("\n⚠️  WARNING: No OCR engine available!")
        print("Install at least one:")
        print("  - Tesseract: sudo dnf install tesseract")
        print("  - EasyOCR: pip install easyocr")
    
    return deps


def main():
    """Main demo"""
    print("\n" + "=" * 60)
    print("INDIAN PLATE RECOGNITION - SIMPLE DEMO")
    print("=" * 60)
    print()
    
    # Check dependencies
    deps = check_dependencies()
    
    if not deps.get('core'):
        print("\n❌ Core dependencies missing. Cannot proceed.")
        return
    
    print()
    
    # Create synthetic plates
    plates = create_synthetic_plates()
    
    # Run OCR
    results = run_ocr_demo(plates)
    
    # Generate report
    df = generate_report(results)
    
    print("\n" + "=" * 60)
    print("✅ DEMO COMPLETED")
    print("=" * 60)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"  - Synthetic plates: {OUTPUT_DIR}/plates/")
    print(f"  - Results: {OUTPUT_DIR}/result_*.jpg")
    print(f"  - CSV report: {OUTPUT_DIR}/ocr_results.csv")
    
    if not deps.get('tesseract') and not deps.get('easyocr'):
        print("\n⚠️  Note: No OCR engine was available for this demo.")
        print("Install Tesseract or EasyOCR for actual text recognition.")


if __name__ == "__main__":
    main()
