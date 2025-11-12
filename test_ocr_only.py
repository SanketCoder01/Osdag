#!/usr/bin/env python3
"""
Test OCR functionality without full pipeline
Creates a sample license plate image and tests OCR
"""

import os
import cv2
import numpy as np
import re

def create_sample_plate():
    """Create a synthetic license plate image for testing"""
    # Create white background
    img = np.ones((100, 300, 3), dtype=np.uint8) * 255
    
    # Add border
    cv2.rectangle(img, (5, 5), (295, 95), (0, 0, 0), 2)
    
    # Add sample text (Indian plate format)
    plate_text = "MH12AB1234"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    thickness = 3
    
    # Get text size
    (text_width, text_height), _ = cv2.getTextSize(plate_text, font, font_scale, thickness)
    
    # Center text
    x = (300 - text_width) // 2
    y = (100 + text_height) // 2
    
    # Draw text
    cv2.putText(img, plate_text, (x, y), font, font_scale, (0, 0, 0), thickness)
    
    return img, plate_text


def test_tesseract(img):
    """Test Tesseract OCR"""
    print("\n" + "=" * 60)
    print("Testing Tesseract OCR")
    print("=" * 60)
    
    try:
        import pytesseract
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Try different PSM modes
        whitelist = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        
        for psm in [7, 8, 11]:
            config = f"--psm {psm} -c tessedit_char_whitelist={whitelist}"
            text = pytesseract.image_to_string(gray, config=config)
            text = text.strip().replace(" ", "").replace("\n", "")
            print(f"  PSM {psm}: '{text}'")
        
        return True
    except Exception as e:
        print(f"❌ Tesseract error: {e}")
        return False


def test_easyocr(img):
    """Test EasyOCR"""
    print("\n" + "=" * 60)
    print("Testing EasyOCR")
    print("=" * 60)
    
    try:
        import easyocr
        
        print("Initializing EasyOCR reader (this may take a moment)...")
        reader = easyocr.Reader(['en'], gpu=False)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        results = reader.readtext(rgb, detail=1)
        
        for bbox, text, conf in results:
            print(f"  Text: '{text}' (confidence: {conf:.2f})")
        
        return True
    except Exception as e:
        print(f"❌ EasyOCR error: {e}")
        return False


def test_opencv():
    """Test OpenCV"""
    print("\n" + "=" * 60)
    print("Testing OpenCV")
    print("=" * 60)
    
    try:
        import cv2
        print(f"✅ OpenCV version: {cv2.__version__}")
        
        # Test basic operations
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        print("✅ Basic image operations working")
        return True
    except Exception as e:
        print(f"❌ OpenCV error: {e}")
        return False


def test_ultralytics():
    """Test Ultralytics YOLO"""
    print("\n" + "=" * 60)
    print("Testing Ultralytics YOLO")
    print("=" * 60)
    
    try:
        from ultralytics import YOLO
        print("✅ Ultralytics imported successfully")
        
        # Try to load a model (will download if not present)
        print("Loading YOLOv8n model (this may download ~6MB)...")
        model = YOLO('yolov8n.pt')
        print("✅ YOLOv8n model loaded successfully")
        
        return True
    except Exception as e:
        print(f"❌ Ultralytics error: {e}")
        return False


def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("INDIAN PLATE RECOGNITION - COMPONENT TESTS")
    print("=" * 60)
    
    # Create output directory
    os.makedirs("test_output", exist_ok=True)
    
    # Create sample plate
    print("\nCreating sample license plate image...")
    sample_img, expected_text = create_sample_plate()
    
    # Save sample
    sample_path = "test_output/sample_plate.jpg"
    cv2.imwrite(sample_path, sample_img)
    print(f"✅ Sample plate saved: {sample_path}")
    print(f"   Expected text: {expected_text}")
    
    # Run tests
    results = {
        'OpenCV': test_opencv(),
        'Tesseract': test_tesseract(sample_img),
        'EasyOCR': test_easyocr(sample_img),
        'Ultralytics': test_ultralytics()
    }
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for component, status in results.items():
        status_str = "✅ PASS" if status else "❌ FAIL"
        print(f"{component:15s}: {status_str}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n✅ All tests passed! System is ready.")
        print("\nYou can now run the full pipeline:")
        print("  python3 indian_plate_recognition.py")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
        print("\nTo install dependencies:")
        print("  bash setup.sh")
    
    return all_passed


if __name__ == "__main__":
    main()
