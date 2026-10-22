#!/usr/bin/env python3
"""
YOLO12 Inference Script

Run object detection on images or videos using trained YOLO12 models.

Usage:
    python src/inference.py --model outputs/weights/best.pt --source image.jpg
    python src/inference.py --model best.pt --source video.mp4 --save
    python src/inference.py --model best.pt --source 0  # webcam
"""

import argparse
import os
from pathlib import Path
from datetime import datetime

import cv2
from ultralytics import YOLO


def run_inference(model_path, source, conf, iou, save, show):
    """Run inference on images, videos, or webcam."""
    print(f"\n{'='*60}")
    print(f"YOLO12 Inference")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    print(f"Source: {source}")
    print(f"Confidence Threshold: {conf}")
    print(f"IoU Threshold: {iou}")
    print(f"{'='*60}\n")
    
    # Load model
    model = YOLO(model_path)
    
    # Create output directory
    if save:
        save_dir = Path('outputs/predictions') / f"inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"Results will be saved to: {save_dir}\n")
    else:
        save_dir = None
    
    # Determine source type
    source_type = 'image'
    if source.isdigit():
        source_type = 'webcam'
    elif source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        source_type = 'video'
    elif os.path.isdir(source):
        source_type = 'directory'
    
    print(f"Source type: {source_type}")
    print(f"Running inference...\n")

    # Run inference
    results = model.predict(
        source=source,
        conf=conf,
        iou=iou,
        save=save,
        project=str(save_dir) if save_dir else None,
        name='results' if save_dir else None,
        exist_ok=True,
        show=show,
        labels=True,        # Show class labels
        boxes=True,         # Show bounding boxes
    )
    
    # Process and display results
    print(f"\n{'='*60}")
    print(f"Inference Complete")
    print(f"{'='*60}")

    total_objects = 0
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            num_objects = len(boxes)
            total_objects += num_objects

            # Print detections with confidence percentage
            print(f"\nDetections:")
            for box in boxes:
                cls = int(box.cls[0])
                conf_score = float(box.conf[0])
                class_name = model.names[cls]
                conf_percentage = conf_score * 100
                print(f"  • {class_name}: {conf_percentage:.1f}% confidence")

    print(f"\nTotal objects detected: {total_objects}")
    
    if save_dir:
        print(f"Results saved to: {save_dir}")
    
    print(f"{'='*60}\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Run YOLO12 inference')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model weights (.pt file)')
    parser.add_argument('--source', type=str, required=True,
                        help='Source: image, video, directory, or webcam (0)')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence threshold (default: 0.5)')
    parser.add_argument('--iou', type=float, default=0.5,
                        help='IoU threshold for NMS (default: 0.5)')
    parser.add_argument('--save', action='store_true',
                        help='Save results to outputs/predictions/')
    parser.add_argument('--show', action='store_true',
                        help='Display results in window')
    
    args = parser.parse_args()
    
    # Validate model path
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return
    
    # Run inference
    run_inference(
        model_path=args.model,
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        save=args.save,
        show=args.show,
    )


if __name__ == '__main__':
    main()
