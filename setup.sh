#!/bin/bash
# Setup script for Indian Number Plate Recognition System

echo "=========================================="
echo "Installing System Dependencies"
echo "=========================================="

# Update package manager
sudo dnf update -y

# Install Tesseract OCR
echo "Installing Tesseract OCR..."
sudo dnf install -y tesseract tesseract-langpack-eng

# Install Python development tools
sudo dnf install -y python3-devel gcc gcc-c++ make

# Install OpenCV dependencies
sudo dnf install -y mesa-libGL

echo ""
echo "=========================================="
echo "Installing Python Dependencies"
echo "=========================================="

# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

echo ""
echo "=========================================="
echo "Verifying Installation"
echo "=========================================="

# Check Tesseract
tesseract --version

# Check Python packages
python3 -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
python3 -c "import ultralytics; print('Ultralytics: OK')"
python3 -c "import easyocr; print('EasyOCR: OK')"
python3 -c "import pytesseract; print('PyTesseract: OK')"

echo ""
echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "To run the pipeline:"
echo "  python3 indian_plate_recognition.py"
echo ""
