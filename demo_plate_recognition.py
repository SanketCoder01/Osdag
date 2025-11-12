#!/usr/bin/env python3
"""
Simplified Demo: Indian Number Plate Recognition
This demo shows the key concepts without requiring full dataset download
"""

import os
import sys
import subprocess

print("="*60)
print("Indian Plate Recognition - Demo Setup")
print("="*60)

# Install minimal required packages
print("\nInstalling required packages...")
packages = ['opencv-python', 'numpy', 'matplotlib', 'pillow']

for pkg in packages:
    try:
        __import__(pkg.replace('-', '_'))
        print(f"✓ {pkg} already installed")
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        print(f"✓ {pkg} installed")

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

print("\n" + "="*60)
print("Creating Sample Indian Number Plate")
print("="*60)

def create_sample_plate(text="MH12AB1234", width=520, height=110):
    """Create a synthetic Indian number plate image"""
    # Create white background
    plate = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # Add yellow background (Indian plate color)
    plate[:, :] = [0, 200, 255]  # BGR: Yellow
    
    # Add black border
    cv2.rectangle(plate, (0, 0), (width-1, height-1), (0, 0, 0), 3)
    
    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 2.0
    thickness = 4
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Center text
    x = (width - text_width) // 2
    y = (height + text_height) // 2
    
    # Add text
    cv2.putText(plate, text, (x, y), font, font_scale, (0, 0, 0), thickness)
    
    return plate

def create_sample_scene(plate_numbers=["MH12AB1234", "DL01CD5678", "KA03EF9012"]):
    """Create a scene with multiple vehicles and plates"""
    # Create a larger scene
    scene = np.ones((800, 1200, 3), dtype=np.uint8) * 200
    
    # Add some "road" texture
    scene[600:, :] = [100, 100, 100]
    
    # Add plates at different positions
    positions = [
        (100, 200),   # Top left
        (600, 150),   # Top right
        (350, 500),   # Bottom center
    ]
    
    plate_locations = []
    
    for i, (text, (x, y)) in enumerate(zip(plate_numbers, positions)):
        plate = create_sample_plate(text)
        h, w = plate.shape[:2]
        
        # Add some rotation for realism
        angle = np.random.randint(-5, 5)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        plate = cv2.warpAffine(plate, M, (w, h), borderValue=(200, 200, 200))
        
        # Place plate in scene
        if y + h < scene.shape[0] and x + w < scene.shape[1]:
            scene[y:y+h, x:x+w] = plate
            plate_locations.append({
                'text': text,
                'bbox': (x, y, x+w, y+h)
            })
    
    return scene, plate_locations

def simple_plate_detection(image):
    """Simple plate detection using color and contour detection"""
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Yellow color range for Indian plates
    lower_yellow = np.array([15, 100, 100])
    upper_yellow = np.array([35, 255, 255])
    
    # Create mask
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 5000:  # Filter small detections
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / float(h)
            
            # Indian plates have aspect ratio around 4-5
            if 3.0 < aspect_ratio < 6.0:
                detections.append({
                    'bbox': (x, y, x+w, y+h),
                    'confidence': min(area / 60000, 1.0)  # Normalize
                })
    
    return detections

def visualize_results(image, ground_truth, detections):
    """Visualize detection results"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Original with ground truth
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Ground Truth', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    for gt in ground_truth:
        x1, y1, x2, y2 = gt['bbox']
        rect = Rectangle((x1, y1), x2-x1, y2-y1, 
                        linewidth=2, edgecolor='green', facecolor='none')
        axes[0].add_patch(rect)
        axes[0].text(x1, y1-5, gt['text'], 
                    bbox=dict(boxstyle='round', facecolor='green', alpha=0.7),
                    fontsize=10, color='white', fontweight='bold')
    
    # Detections
    axes[1].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[1].set_title('Detections', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        rect = Rectangle((x1, y1), x2-x1, y2-y1,
                        linewidth=2, edgecolor='red', facecolor='none')
        axes[1].add_patch(rect)
        conf_text = f"Conf: {det['confidence']:.2f}"
        axes[1].text(x1, y1-5, conf_text,
                    bbox=dict(boxstyle='round', facecolor='red', alpha=0.7),
                    fontsize=10, color='white', fontweight='bold')
    
    plt.tight_layout()
    return fig

def calculate_metrics(ground_truth, detections, iou_threshold=0.5):
    """Calculate detection metrics"""
    def calculate_iou(box1, box2):
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    true_positives = 0
    matched_gt = set()
    
    for det in detections:
        for i, gt in enumerate(ground_truth):
            if i in matched_gt:
                continue
            
            iou = calculate_iou(det['bbox'], gt['bbox'])
            if iou >= iou_threshold:
                true_positives += 1
                matched_gt.add(i)
                break
    
    false_positives = len(detections) - true_positives
    false_negatives = len(ground_truth) - true_positives
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

# Main demo
print("\n1. Creating synthetic scene with number plates...")
scene, ground_truth = create_sample_scene()
print(f"✓ Created scene with {len(ground_truth)} plates")

print("\n2. Running simple plate detection...")
detections = simple_plate_detection(scene)
print(f"✓ Detected {len(detections)} potential plates")

print("\n3. Calculating metrics...")
metrics = calculate_metrics(ground_truth, detections)
print(f"✓ Precision: {metrics['precision']:.2%}")
print(f"✓ Recall: {metrics['recall']:.2%}")
print(f"✓ F1 Score: {metrics['f1_score']:.2%}")

print("\n4. Saving results...")
os.makedirs('demo_output', exist_ok=True)

# Save scene
cv2.imwrite('demo_output/scene.jpg', scene)
print("✓ Saved scene to demo_output/scene.jpg")

# Save visualization
fig = visualize_results(scene, ground_truth, detections)
fig.savefig('demo_output/detection_results.png', dpi=150, bbox_inches='tight')
print("✓ Saved visualization to demo_output/detection_results.png")

# Save individual plates
for i, gt in enumerate(ground_truth):
    x1, y1, x2, y2 = gt['bbox']
    plate_crop = scene[y1:y2, x1:x2]
    cv2.imwrite(f'demo_output/plate_{i}_{gt["text"]}.jpg', plate_crop)
print(f"✓ Saved {len(ground_truth)} plate crops")

print("\n" + "="*60)
print("Demo Summary")
print("="*60)
print(f"Ground Truth Plates: {len(ground_truth)}")
for gt in ground_truth:
    print(f"  - {gt['text']}")

print(f"\nDetections: {len(detections)}")
print(f"True Positives: {metrics['true_positives']}")
print(f"False Positives: {metrics['false_positives']}")
print(f"False Negatives: {metrics['false_negatives']}")

print(f"\nMetrics:")
print(f"  Precision: {metrics['precision']:.2%}")
print(f"  Recall: {metrics['recall']:.2%}")
print(f"  F1 Score: {metrics['f1_score']:.2%}")

print("\n" + "="*60)
print("Next Steps")
print("="*60)
print("1. For full pipeline with real data:")
print("   python3 indian_plate_recognition.py")
print("\n2. Install additional dependencies:")
print("   pip install ultralytics easyocr pytesseract kagglehub")
print("\n3. Setup Kaggle credentials for dataset download")
print("="*60)

plt.show()
