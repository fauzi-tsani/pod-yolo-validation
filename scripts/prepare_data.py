#!/usr/bin/env python3
"""
Data Preparation Script for YOLO12

Utilities for dataset preparation: splitting, validation, and statistics.

Usage:
    python scripts/prepare_data.py split --source images/ --output data/
    python scripts/prepare_data.py split-merged --images data/images/to_annotate --labels data/labels/merged --output data/
    python scripts/prepare_data.py validate --dataset ./data
    python scripts/prepare_data.py stats --dataset ./data
"""

import argparse
import os
import shutil
import random
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.dataset import (
    validate_dataset_structure,
    count_samples,
    count_classes,
    verify_image_label_pairs,
    get_dataset_stats,
    print_dataset_stats,
    load_dataset_config,
)


def split_dataset(source, output, train_ratio, val_ratio, test_ratio, seed):
    """
    Split images and labels into train/val/test sets.

    Args:
        source: Source directory with images (and optional labels)
        output: Output dataset directory
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        seed: Random seed for reproducibility
    """
    print(f"\n{'='*60}")
    print(f"Dataset Split")
    print(f"{'='*60}")
    print(f"Source: {source}")
    print(f"Output: {output}")
    print(f"Ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    print(f"Seed: {seed}")
    print(f"{'='*60}\n")

    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 0.01:
        print(f"Warning: Ratios don't sum to 1.0. Normalizing...")
        train_ratio /= total_ratio
        val_ratio /= total_ratio
        test_ratio /= total_ratio

    # Set random seed
    random.seed(seed)

    # Create output directories
    output_path = Path(output)
    splits = ['train', 'val', 'test']

    for split in splits:
        (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # Get source images
    source_path = Path(source)
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']
    image_files = []

    for ext in image_extensions:
        image_files.extend(source_path.glob(ext))

    if not image_files:
        print(f"No images found in {source}")
        return

    # Shuffle images
    random.shuffle(image_files)

    # Calculate split sizes
    total = len(image_files)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    test_size = total - train_size - val_size

    print(f"Total images: {total}")
    print(f"Train: {train_size} ({train_ratio*100:.1f}%)")
    print(f"Val: {val_size} ({val_ratio*100:.1f}%)")
    print(f"Test: {test_size} ({test_ratio*100:.1f}%)")
    print()

    # Split images
    splits_data = [
        ('train', image_files[:train_size]),
        ('val', image_files[train_size:train_size + val_size]),
        ('test', image_files[train_size + val_size:]),
    ]

    # Check for labels directory
    labels_source = source_path.parent / 'labels' / source_path.name
    has_labels = labels_source.exists()

    if has_labels:
        print(f"Labels found: {labels_source}")
    else:
        print(f"No labels found (images only mode)")

    print()

    # Copy files
    for split_name, files in splits_data:
        print(f"Processing {split_name} split ({len(files)} images)...")

        for image_file in files:
            # Copy image
            dst_image = output_path / 'images' / split_name / image_file.name
            shutil.copy2(image_file, dst_image)

            # Copy label if exists
            if has_labels:
                label_file = labels_source / image_file.with_suffix('.txt').name
                if label_file.exists():
                    dst_label = output_path / 'labels' / split_name / image_file.with_suffix('.txt').name
                    shutil.copy2(label_file, dst_label)

    print()
    print(f"{'='*60}")
    print(f"Split Complete!")
    print(f"{'='*60}")
    print(f"Output directory: {output}")
    print()

    # Show statistics
    print("Statistics:")
    for split in splits:
        stats = count_samples(output, split)
        print(f"  {split}: {stats['images']} images, {stats['labels']} labels")

    print()
    print("Next steps:")
    print(f"  1. Validate: python scripts/prepare_data.py validate --dataset {output}")
    print("  2. Update configs/dataset.yaml with correct paths")
    print("  3. Train: ./scripts/train.sh train")


def split_merged_labels(images_dir, labels_dir, output, train_ratio, val_ratio, seed):
    """
    Split images with pre-existing merged labels into train/val sets.
    
    This is for when you already have labels in a merged folder and just need
    to distribute them to train/val splits.

    Args:
        images_dir: Directory with images
        labels_dir: Directory with merged labels
        output: Output dataset directory
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        seed: Random seed for reproducibility
    """
    print(f"\n{'='*60}")
    print(f"Split Merged Labels")
    print(f"{'='*60}")
    print(f"Images: {images_dir}")
    print(f"Labels: {labels_dir}")
    print(f"Output: {output}")
    print(f"Ratios: train={train_ratio}, val={val_ratio}")
    print(f"Seed: {seed}")
    print(f"{'='*60}\n")

    # Set random seed
    random.seed(seed)

    # Create output directories
    output_path = Path(output)
    (output_path / 'images' / 'train').mkdir(parents=True, exist_ok=True)
    (output_path / 'images' / 'val').mkdir(parents=True, exist_ok=True)
    (output_path / 'labels' / 'train').mkdir(parents=True, exist_ok=True)
    (output_path / 'labels' / 'val').mkdir(parents=True, exist_ok=True)

    # Get all images
    images_path = Path(images_dir)
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']
    image_files = []

    for ext in image_extensions:
        image_files.extend(images_path.glob(ext))
        image_files.extend(images_path.glob(ext.upper()))

    if not image_files:
        print(f"No images found in {images_dir}")
        return

    # Shuffle images
    random.shuffle(image_files)

    # Calculate split sizes
    total = len(image_files)
    train_size = int(total * train_ratio)
    val_size = total - train_size

    print(f"Total images: {total}")
    print(f"Train: {train_size} ({train_ratio*100:.1f}%)")
    print(f"Val: {val_size} ({val_ratio*100:.1f}%)")
    print()

    # Get labels directory
    labels_path = Path(labels_dir)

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
        dst_image = output_path / 'images' / split_name / image_file.name
        shutil.copy2(image_file, dst_image)

        # Copy label if exists
        label_file = labels_path / image_file.with_suffix('.txt').name
        if label_file.exists():
            dst_label = output_path / 'labels' / split_name / image_file.with_suffix('.txt').name
            shutil.copy2(label_file, dst_label)
            labels_copied += 1

    print(f"{'='*60}")
    print(f"Split Complete!")
    print(f"{'='*60}")
    print(f"Images distributed:")
    print(f"  Train: {train_count} images")
    print(f"  Val: {val_count} images")
    print(f"Labels copied: {labels_copied}")
    print(f"Output directory: {output}")
    print()

    # Show statistics
    print("Statistics:")
    for split in ['train', 'val']:
        stats = count_samples(output, split)
        print(f"  {split}: {stats['images']} images, {stats['labels']} labels")

    print()
    print("Next steps:")
    print(f"  1. Validate: python scripts/prepare_data.py validate --dataset {output}")
    print("  2. Update configs/dataset.yaml with correct paths")
    print("  3. Train: ./scripts/train.sh train --platform local")


def validate_dataset(dataset_path):
    """
    Validate dataset structure and contents.

    Args:
        dataset_path: Path to dataset root
    """
    print(f"\n{'='*60}")
    print(f"Dataset Validation")
    print(f"{'='*60}")
    print(f"Dataset: {dataset_path}")
    print(f"{'='*60}\n")

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        print(f"Error: Dataset not found: {dataset_path}")
        return False

    # Validate structure
    is_valid, issues = validate_dataset_structure(dataset_path)

    if issues:
        print("Issues found:")
        for issue in issues:
            print(f"  ✗ {issue}")
    else:
        print("✓ Dataset structure is valid")

    print()

    # Check each split
    for split in ['train', 'val', 'test']:
        split_path = dataset_path / 'images' / split
        if split_path.exists():
            print(f"{split.upper()} split:")
            stats = count_samples(dataset_path, split)
            print(f"  Images: {stats['images']}")
            print(f"  Labels: {stats['labels']}")

            if stats['missing_labels'] > 0:
                print(f"  ⚠ Missing labels: {stats['missing_labels']}")

            # Verify pairs
            pairs = verify_image_label_pairs(dataset_path, split)
            print(f"  Matched pairs: {pairs['matched']}")

            if pairs['images_without_labels']:
                print(f"  Images without labels: {len(pairs['images_without_labels'])}")

            if pairs['labels_without_images']:
                print(f"  Labels without images: {len(pairs['labels_without_images'])}")

            # Class distribution
            classes = count_classes(dataset_path, split)
            if classes:
                print(f"  Classes:")
                for cls_id, count in sorted(classes.items()):
                    print(f"    Class {cls_id}: {count} objects")

            print()

    # Overall statistics
    print("Overall Statistics:")
    stats = get_dataset_stats(dataset_path)
    print_dataset_stats(stats)

    return is_valid


def show_stats(dataset_path):
    """
    Show detailed dataset statistics.

    Args:
        dataset_path: Path to dataset root
    """
    print(f"\n{'='*60}")
    print(f"Dataset Statistics")
    print(f"{'='*60}")
    print(f"Dataset: {dataset_path}")
    print(f"{'='*60}\n")

    stats = get_dataset_stats(dataset_path)
    print_dataset_stats(stats)


def main():
    parser = argparse.ArgumentParser(description='Prepare dataset for YOLO12 training')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Split command
    split_parser = subparsers.add_parser('split', help='Split dataset into train/val/test')
    split_parser.add_argument('--source', type=str, required=True,
                              help='Source directory with images')
    split_parser.add_argument('--output', type=str, required=True,
                              help='Output dataset directory')
    split_parser.add_argument('--ratios', type=str, default='0.8,0.2,0.0',
                              help='Train/val/test ratios (default: 0.8,0.2,0.0)')
    split_parser.add_argument('--seed', type=int, default=42,
                              help='Random seed (default: 42)')

    # Split-merged command (for Colab)
    split_merged_parser = subparsers.add_parser('split-merged', 
                                                 help='Split images with merged labels into train/val')
    split_merged_parser.add_argument('--images', type=str, required=True,
                                     help='Directory with images')
    split_merged_parser.add_argument('--labels', type=str, required=True,
                                     help='Directory with merged labels')
    split_merged_parser.add_argument('--output', type=str, required=True,
                                     help='Output dataset directory')
    split_merged_parser.add_argument('--ratios', type=str, default='0.8,0.2',
                                     help='Train/val ratios (default: 0.8,0.2)')
    split_merged_parser.add_argument('--seed', type=int, default=42,
                                     help='Random seed (default: 42)')

    # Validate command
    validate_parser = subparsers.add_parser('validate', help='Validate dataset structure')
    validate_parser.add_argument('--dataset', type=str, required=True,
                                 help='Path to dataset root')

    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show dataset statistics')
    stats_parser.add_argument('--dataset', type=str, required=True,
                              help='Path to dataset root')

    args = parser.parse_args()

    if args.command == 'split':
        ratios = [float(r) for r in args.ratios.split(',')]
        if len(ratios) == 2:
            ratios.append(0.0)
        elif len(ratios) != 3:
            print("Error: Ratios must be 2 or 3 values (train,val or train,val,test)")
            return

        split_dataset(
            source=args.source,
            output=args.output,
            train_ratio=ratios[0],
            val_ratio=ratios[1],
            test_ratio=ratios[2],
            seed=args.seed,
        )

    elif args.command == 'split-merged':
        ratios = [float(r) for r in args.ratios.split(',')]
        if len(ratios) == 3:
            ratios = ratios[:2]  # Only use train/val for split-merged
        elif len(ratios) != 2:
            print("Error: Ratios must be 2 values (train,val)")
            return

        split_merged_labels(
            images_dir=args.images,
            labels_dir=args.labels,
            output=args.output,
            train_ratio=ratios[0],
            val_ratio=ratios[1],
            seed=args.seed,
        )

    elif args.command == 'validate':
        validate_dataset(args.dataset)

    elif args.command == 'stats':
        show_stats(args.dataset)

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
