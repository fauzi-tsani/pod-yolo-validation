#!/usr/bin/env python3
"""
Prepare Dataset for Google Colab

Splits merged labels into train/val sets for YOLO12 training.

Usage:
    python prepare_data.py
"""

import os
import shutil
import random
from pathlib import Path

# Configuration
random.seed(42)
TRAIN_RATIO = 0.8
VAL_RATIO = 0.2

# Directories
IMAGES_DIR = Path('data/images/to_annotate')
LABELS_DIR = Path('data/labels/merged')
OUTPUT_DIR = Path('data')

# Create output directories
print("=" * 60)
print("Preparing Dataset for Training")
print("=" * 60)
print(f"Images: {IMAGES_DIR}")
print(f"Labels: {LABELS_DIR}")
print(f"Output: {OUTPUT_DIR}")
print(f"Ratios: train={TRAIN_RATIO}, val={VAL_RATIO}")
print("=" * 60)
print()

# Create train/val directories
for split in ['train', 'val']:
    (OUTPUT_DIR / 'images' / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / 'labels' / split).mkdir(parents=True, exist_ok=True)

# Get all images
image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']
image_files = []

for ext in image_extensions:
    image_files.extend(IMAGES_DIR.glob(ext))
    image_files.extend(IMAGES_DIR.glob(ext.upper()))

if not image_files:
    print("No images found!")
    exit(1)

# Shuffle images
random.shuffle(image_files)

# Calculate split sizes
total = len(image_files)
train_size = int(total * TRAIN_RATIO)
val_size = total - train_size

print(f"Total images: {total}")
print(f"Train: {train_size} ({TRAIN_RATIO*100:.1f}%)")
print(f"Val: {val_size} ({VAL_RATIO*100:.1f}%)")
print()

# Distribute images and labels
train_count = 0
val_count = 0
labels_copied = 0

for i, image_file in enumerate(image_files):
    if i < train_size:
        split_name = 'train'
        train_count += 1
    else:
        split_name = 'val'
        val_count += 1

    # Copy image
    dst_image = OUTPUT_DIR / 'images' / split_name / image_file.name
    shutil.copy2(image_file, dst_image)

    # Copy label if exists
    label_file = LABELS_DIR / image_file.with_suffix('.txt').name
    if label_file.exists():
        dst_label = OUTPUT_DIR / 'labels' / split_name / image_file.with_suffix('.txt').name
        shutil.copy2(label_file, dst_label)
        labels_copied += 1

print("=" * 60)
print("Dataset Ready!")
print("=" * 60)
print(f"Images distributed:")
print(f"  Train: {train_count} images")
print(f"  Val: {val_count} images")
print(f"Labels copied: {labels_copied}")
print()

# Count classes
print("Class distribution:")
train_labels = list((OUTPUT_DIR / 'labels' / 'train').glob('*.txt'))
val_labels = list((OUTPUT_DIR / 'labels' / 'val').glob('*.txt'))

person_train = sum(1 for f in train_labels for line in open(f) if line.startswith('0 '))
package_train = sum(1 for f in train_labels for line in open(f) if line.startswith('1 '))
person_val = sum(1 for f in val_labels for line in open(f) if line.startswith('0 '))
package_val = sum(1 for f in val_labels for line in open(f) if line.startswith('1 '))

print(f"  Train: person={person_train}, package={package_train}")
print(f"  Val: person={person_val}, package={package_val}")
print()

print("Next steps:")
print("  1. Update configs/dataset.yaml if needed")
print("  2. Run training:")
print("     !python scripts/train.py --config configs/yolo12_colab_config.yaml")
print("     OR")
print("     !./scripts/train.sh train --platform colab")
print("=" * 60)
