#!/usr/bin/env python3
"""
Transfer Learning from COCO-pretrained YOLO12 for Person-Class Detection

This script implements transfer learning from COCO-pretrained YOLO12 models
to address class imbalance in custom datasets.

Strategy: COCO Pretraining → Fine-tune for Custom Classes
- Load COCO-pretrained YOLO12 weights (80 classes)
- Replace detection head with custom 2-class head (person, package)
- Fine-tune all layers on custom dataset
- Person class benefits from COCO's 300K+ person annotations

Usage:
    python scripts/transfer_learning_coco_yolo12.py --model yolo12n --epochs 100
    python scripts/transfer_learning_coco_yolo12.py --model yolo12s --epochs 100
"""

import argparse
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import torch


def parse_args():
    parser = argparse.ArgumentParser(description='Transfer Learning from COCO - YOLO12')
    parser.add_argument('--model', type=str, default='yolo12n',
                        choices=['yolo12n', 'yolo12s', 'yolo12m', 'yolo12l', 'yolo12x'],
                        help='Base YOLO12 model architecture')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--freeze-backbone', action='store_true',
                        help='Freeze backbone layers (only train head)')
    parser.add_argument('--freeze-until', type=int, default=None,
                        help='Freeze layers up to this layer index')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='SGD',
                        choices=['SGD', 'Adam', 'AdamW', 'RMSProp'],
                        help='Optimizer to use')
    parser.add_argument('--data', type=str, default='configs/dataset.yaml',
                        help='Dataset config file')
    parser.add_argument('--output', type=str, default='outputs/transfer_learning_yolo12',
                        help='Output directory')
    parser.add_argument('--coco-pretrained', type=str, default=None,
                        help='Path to COCO-pretrained weights (auto-downloads if None)')
    return parser.parse_args()


def load_coco_pretrained_model(model_name):
    """
    Load COCO-pretrained YOLO12 model.
    
    COCO classes include 'person' as class 0, which is what we want to leverage.
    """
    print(f"\n{'='*60}")
    print(f"Loading COCO-pretrained {model_name}...")
    print(f"{'='*60}")
    
    # Ultralytics automatically downloads COCO-pretrained weights
    model = YOLO(f'{model_name}.pt')
    
    print(f"\nModel loaded: {model_name}.pt")
    print(f"Original classes: {len(model.names)} (COCO 80 classes)")
    print(f"Person class in COCO: {model.names.get(0, 'N/A')}")
    
    return model


def prepare_model_for_transfer(model, num_classes=2, freeze_backbone=False, freeze_until=None):
    """
    Prepare model for transfer learning.
    
    Args:
        model: COCO-pretrained YOLO12 model
        num_classes: Number of classes in target dataset (2: person, package)
        freeze_backbone: If True, freeze all backbone layers
        freeze_until: If set, freeze layers up to this layer index
    """
    print(f"\n{'='*60}")
    print(f"Preparing model for transfer learning...")
    print(f"{'='*60}")
    
    # Display model architecture
    print(f"\nModel loaded successfully")
    print(f"Model type: {type(model.model).__name__}")
    
    # Freeze layers if requested
    if freeze_backbone:
        print(f"\nFreezing backbone layers (0-9)...")
        for i, layer in enumerate(model.model.model[:10]):
            for param in layer.parameters():
                param.requires_grad = False
        print(f"✓ Backbone frozen (layers 0-9)")
    
    if freeze_until is not None:
        print(f"\nFreezing layers 0 to {freeze_until}...")
        for i, layer in enumerate(model.model.model[:freeze_until]):
            for param in layer.parameters():
                param.requires_grad = False
        print(f"✓ Frozen layers 0-{freeze_until}")
    
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    print(f"\nParameter summary:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    print(f"  Frozen: {frozen_params:,} ({100*frozen_params/total_params:.1f}%)")
    
    return model


def train_transfer_learning(model, args):
    """
    Train model with transfer learning.
    """
    print(f"\n{'='*60}")
    print(f"Starting Transfer Learning Training")
    print(f"{'='*60}")
    print(f"Dataset: {args.data}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch}")
    print(f"Learning rate: {args.lr}")
    print(f"Optimizer: {args.optimizer}")
    print(f"Output directory: {args.output}")
    print(f"{'='*60}\n")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Train
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,
        lr0=args.lr,
        lrf=0.1,
        optimizer=args.optimizer,
        workers=0,  # Memory-safe
        cache=False,
        patience=50,
        project=str(output_dir),
        name=f"{args.model}_coco_transfer_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        exist_ok=True,
        pretrained=True,  # Use COCO weights
        verbose=True,
    )
    
    return results


def main():
    args = parse_args()
    
    print(f"\n{'='*60}")
    print(f"Transfer Learning from COCO-pretrained YOLO12")
    print(f"{'='*60}")
    print(f"Base model: {args.model}")
    print(f"Strategy: COCO Pretraining → Fine-tune for 2 classes")
    print(f"{'='*60}\n")
    
    # Step 1: Load COCO-pretrained model
    model = load_coco_pretrained_model(args.model)
    
    # Step 2: Prepare model for transfer learning
    model = prepare_model_for_transfer(
        model,
        num_classes=2,  # person, package
        freeze_backbone=args.freeze_backbone,
        freeze_until=args.freeze_until
    )
    
    # Step 3: Train with transfer learning
    results = train_transfer_learning(model, args)
    
    print(f"\n{'='*60}")
    print(f"Transfer Learning Complete!")
    print(f"{'='*60}")
    print(f"Results saved to: {results.save_dir}")
    print(f"Best model: {results.save_dir}/weights/best.pt")
    print(f"{'='*60}\n")
    
    return 0


if __name__ == '__main__':
    exit(main())
