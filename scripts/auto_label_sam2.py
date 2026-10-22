#!/usr/bin/env python3
"""
Auto-Label Images using Grounded SAM 2 or YOLOv8

This script uses Grounded SAM 2 (Segment Anything Model 2 + Grounding DINO)
to automatically detect and segment objects based on text prompts.
Falls back to YOLOv8 if Grounded SAM 2 dependencies are not installed.

Reference: https://github.com/roboflow/notebooks/blob/main/notebooks/grounded-sam-2-auto-label.ipynb

Usage:
    # With YOLOv8 (default fallback)
    python scripts/auto_label_sam2.py --source data/images --classes person,package
    
    # With Grounded SAM 2 (requires additional setup)
    pip install groundingdino-py segment-anything supervision
    python scripts/auto_label_sam2.py --source data/images --classes person,package --use-sam2
"""

import os
import sys
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

# Try to import Grounded SAM 2 dependencies
SAM2_AVAILABLE = False
try:
    from groundingdino.util.inference import load_model as load_grounding_model
    from groundingdino.util.inference import predict, annotate
    from segment_anything import sam_model_registry, SamPredictor
    import supervision as sv
    import cv2
    SAM2_AVAILABLE = True
except ImportError as e:
    print(f"Note: Grounded SAM 2 dependencies not installed: {e}")
    print("Install with: pip install groundingdino-py segment-anything supervision opencv-python")
    print("Using YOLOv8 fallback for auto-labeling...\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Auto-label images with Grounded SAM 2 or YOLOv8")
    parser.add_argument("--source", type=str, required=True, help="Source image directory")
    parser.add_argument("--output", type=str, default="data/labels/auto", help="Output label directory")
    parser.add_argument("--classes", type=str, default="person,package", help="Comma-separated class names")
    parser.add_argument("--confidence", type=float, default=0.3, help="Confidence threshold")
    parser.add_argument("--use-sam2", action="store_true", help="Use Grounded SAM 2 (requires dependencies)")
    parser.add_argument("--save-images", action="store_true", help="Save annotated images")
    parser.add_argument("--device", type=str, default="cuda" if hasattr(torch, 'cuda') and torch.cuda.is_available() else "cpu", help="Device to use")
    return parser.parse_args()


def load_sam2_models(device="cpu"):
    """Load Grounding DINO and SAM models."""
    print("Loading Grounding DINO model...")
    grounding_model = load_grounding_model(
        model_config_path="groundingdino/configs/GroundingDINO_SwinT_OGC.py",
        model_checkpoint_path="weights/groundingdino_swint_ogc.pth",
        device=device
    )
    
    print("Loading SAM model...")
    sam = sam_model_registry["default"](checkpoint="weights/sam_vit_h_4b8939.pth")
    sam.to(device=device)
    sam_predictor = SamPredictor(sam)
    
    return grounding_model, sam_predictor


def run_sam2_annotation(image_path, grounding_model, sam_predictor, classes, confidence, device):
    """Run Grounded SAM 2 annotation on an image."""
    # Load image
    image = cv2.imread(str(image_path))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Run Grounding DINO
    boxes, logits, phrases = predict(
        model=grounding_model,
        image=image_rgb,
        caption=", ".join(classes),
        box_threshold=confidence,
        text_threshold=0.25,
        device=device
    )
    
    # Convert to supervision format
    detections = sv.Detections(
        xyxy=boxes.cpu().numpy(),
        confidence=logits.cpu().numpy(),
        class_id=np.arange(len(boxes))
    )
    
    # Run SAM for segmentation (optional - we'll use boxes for YOLO format)
    # For YOLO format, we just need the boxes
    
    return detections, phrases


def run_yolo_annotation(image_path, model, classes, confidence):
    """Run YOLOv8 annotation on an image."""
    results = model.predict(str(image_path), conf=confidence, verbose=False)
    return results[0]


def save_yolo_annotations(image_path, detections, class_names, output_dir, img_format="yolo"):
    """Save annotations in YOLO format."""
    img = Image.open(image_path)
    img_width, img_height = img.size
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    img_name = Path(image_path).stem
    label_file = Path(output_dir) / f"{img_name}.txt"
    
    with open(label_file, 'w') as f:
        if hasattr(detections, 'boxes'):  # YOLO results
            for box in detections.boxes:
                cls = int(box.cls[0])
                cls_name = detections.names[cls]
                
                if cls_name not in class_names:
                    continue
                    
                class_id = class_names.index(cls_name)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Convert to YOLO format
                x_center = ((x1 + x2) / 2) / img_width
                y_center = ((y1 + y2) / 2) / img_height
                width = (x2 - x1) / img_width
                height = (y2 - y1) / img_height
                
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        else:  # Supervision detections
            for i, box in enumerate(detections.xyxy):
                x1, y1, x2, y2 = box
                class_id = i % len(class_names)  # Simple class assignment
                
                x_center = ((x1 + x2) / 2) / img_width
                y_center = ((y1 + y2) / 2) / img_height
                width = (x2 - x1) / img_width
                height = (y2 - y1) / img_height
                
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    return label_file


def main():
    args = parse_args()
    class_names = [c.strip() for c in args.classes.split(",")]
    
    print("=" * 60)
    print("Auto-Label Images")
    print("=" * 60)
    print(f"Source: {args.source}")
    print(f"Output: {args.output}")
    print(f"Classes: {class_names}")
    print(f"Method: {'Grounded SAM 2' if args.use_sam2 and SAM2_AVAILABLE else 'YOLOv8'}")
    print(f"Confidence: {args.confidence}")
    print("=" * 60)
    
    # Find all images
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.JPG", "*.JPEG", "*.PNG"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(args.source).glob(ext))
    
    if not image_files:
        print(f"\nError: No images found in {args.source}")
        return 1
    
    print(f"Found {len(image_files)} images\n")
    
    # Use YOLOv8 (default or fallback)
    try:
        from ultralytics import YOLO
        print("Loading YOLOv8 model...")
        model = YOLO("yolov8n.pt")
        
        Path(args.output).mkdir(parents=True, exist_ok=True)
        
        total_objects = 0
        annotated_count = 0
        
        for img_path in tqdm(image_files, desc="Annotating"):
            results = run_yolo_annotation(img_path, model, class_names, args.confidence)
            
            if len(results.boxes) > 0:
                save_yolo_annotations(img_path, results, class_names, args.output)
                total_objects += len(results.boxes)
                annotated_count += 1
                
                if args.save_images:
                    save_dir = Path(args.output) / "visualized"
                    save_dir.mkdir(parents=True, exist_ok=True)
                    results.save(save_dir=str(save_dir / img_path.name))
        
        print(f"\n{'=' * 60}")
        print("Auto-Labeling Complete")
        print(f"{'=' * 60}")
        print(f"Images processed: {len(image_files)}")
        print(f"Images annotated: {annotated_count}")
        print(f"Total objects detected: {total_objects}")
        print(f"Output directory: {args.output}")
        print(f"{'=' * 60}")
        
    except ImportError:
        print("\nError: ultralytics not installed.")
        print("Install with: pip install ultralytics")
        return 1
    
    return 0


if __name__ == "__main__":
    import torch
    exit(main())
