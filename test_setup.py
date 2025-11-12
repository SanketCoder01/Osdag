#!/usr/bin/env python3
"""
Test script to verify all dependencies and setup
"""

import sys
import subprocess

def test_python_version():
    """Check Python version"""
    print("Testing Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} (OK)")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor}.{version.micro} (Need 3.8+)")
        return False

def test_package(package_name, import_name=None):
    """Test if a package can be imported"""
    if import_name is None:
        import_name = package_name.replace('-', '_')
    
    try:
        __import__(import_name)
        print(f"✓ {package_name}")
        return True
    except ImportError:
        print(f"✗ {package_name} (not installed)")
        return False

def test_tesseract():
    """Test if Tesseract is installed"""
    print("\nTesting Tesseract OCR...")
    try:
        result = subprocess.run(
            ['tesseract', '--version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            version_line = result.stdout.split('\n')[0]
            print(f"✓ {version_line}")
            return True
        else:
            print("✗ Tesseract not found")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("✗ Tesseract not installed")
        print("  Install with: sudo apt-get install tesseract-ocr")
        return False

def test_kaggle_credentials():
    """Test if Kaggle credentials are configured"""
    print("\nTesting Kaggle credentials...")
    import os
    
    kaggle_json_paths = [
        os.path.expanduser('~/.kaggle/kaggle.json'),
        os.path.join(os.getcwd(), 'kaggle.json')
    ]
    
    for path in kaggle_json_paths:
        if os.path.exists(path):
            print(f"✓ Found kaggle.json at {path}")
            return True
    
    print("✗ kaggle.json not found")
    print("  Setup instructions:")
    print("  1. Go to https://www.kaggle.com/settings")
    print("  2. Click 'Create New API Token'")
    print("  3. Save kaggle.json to ~/.kaggle/kaggle.json")
    return False

def main():
    """Run all tests"""
    print("="*60)
    print("Indian Plate Recognition - Setup Test")
    print("="*60)
    
    results = []
    
    # Test Python version
    results.append(("Python Version", test_python_version()))
    
    # Test Python packages
    print("\nTesting Python packages...")
    packages = [
        ('opencv-python', 'cv2'),
        ('numpy', 'numpy'),
        ('pandas', 'pandas'),
        ('matplotlib', 'matplotlib'),
        ('scikit-learn', 'sklearn'),
        ('pyyaml', 'yaml'),
        ('pytesseract', 'pytesseract'),
        ('easyocr', 'easyocr'),
        ('ultralytics', 'ultralytics'),
        ('kagglehub', 'kagglehub'),
    ]
    
    for pkg_name, import_name in packages:
        results.append((pkg_name, test_package(pkg_name, import_name)))
    
    # Test Tesseract
    results.append(("Tesseract OCR", test_tesseract()))
    
    # Test Kaggle credentials
    results.append(("Kaggle Credentials", test_kaggle_credentials()))
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All tests passed! You're ready to run the pipeline.")
        print("\nRun: python3 indian_plate_recognition.py")
        return 0
    else:
        print("\n✗ Some tests failed. Please install missing dependencies.")
        print("\nQuick fix:")
        print("  pip install -r requirements.txt")
        print("  sudo apt-get install tesseract-ocr")
        return 1

if __name__ == "__main__":
    sys.exit(main())
