#!/usr/bin/env python3
"""
Copy Existing Labels from Roboflow Dataset

Copies annotations from 'Proof of Delivery.yolov12' and maps them to our format:
- person (class 0) - from YOLOv8 detection
- package (class 1) - from existing Roboflow labels (classes 2, 3)

Usage:
    python scripts/copy_existing_labels.py --source "Proof of Delivery.yolov12/train" --output data/labels/roboflow
"""

import argparse
import shutil
from pathlib import Path
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Copy existing Roboflow labels")
    parser.add_argument("--source", type=str, default="Proof of Delivery.yolov12/train", help="Source label directory")
    parser.add_argument("--output", type=str, default="data/labels/roboflow", help="Output label directory")
    parser.add_argument("--image-source", type=str, default="data/images/to_annotate", help="Source images to verify")
    return parser.parse_args()


def copy_and_map_labels(source_labels, output_labels, image_source):
    """Copy labels and map class IDs."""
    
    source_path = Path(source_labels)
    output_path = Path(output_labels)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all label files
    label_files = list(source_path.glob("*.txt"))
    
    if not label_files:
        print(f"No label files found in {source_path}")
        return 0, 0, 0
    
    print(f"Found {len(label_files)} label files")
    
    copied = 0
    total_persons = 0
    total_packages = 0
    
    for label_file in tqdm(label_files, desc="Copying labels"):
        # Read existing labels
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        if not lines:
            continue
        
        # Map classes:
        # Roboflow: 0=doors, 1=mailbox, 2=package_label, 3=packages
        # Our format: 0=person, 1=package
        # We'll keep packages (2, 3) as class 1, skip doors/mailbox
        
        new_annotations = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            
            # Map Roboflow classes to our format
            if class_id in [2, 3]:  # package_label, packages -> our class 1 (package)
                new_class_id = 1
                new_annotations.append((new_class_id, x_center, y_center, width, height))
                total_packages += 1
            elif class_id == 0:  # doors -> skip (not person or package)
                continue
            elif class_id == 1:  # mailbox -> skip
                continue
        
        if new_annotations:
            # Write new label file
            output_file = output_path / label_file.name
            with open(output_file, 'w') as f:
                for ann in new_annotations:
                    f.write(f"{ann[0]} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}\n")
            copied += 1
    
    return copied, total_persons, total_packages


def main():
    args = parse_args()
    
    print("=" * 60)
    print("Copy Existing Roboflow Labels")
    print("=" * 60)
    print(f"Source: {args.source}")
    print(f"Output: {args.output}")
    print("=" * 60)
    
    copied, persons, packages = copy_and_map_labels(args.source, args.output, args.image_source)
    
    print(f"\n{'=' * 60}")
    print("Copy Complete")
    print(f"{'=' * 60}")
    print(f"Labels copied: {copied}")
    print(f"Total packages: {packages}")
    print(f"Output directory: {args.output}")
    print(f"{'=' * 60}")
    
    print("\nNote: This copies only package annotations from Roboflow.")
    print("To add person detections, run:")
    print("  python scripts/auto_label_sam2.py --source data/images/to_annotate --classes person")
    
    return 0


if __name__ == "__main__":
    exit(main())
