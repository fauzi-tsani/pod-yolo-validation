#!/usr/bin/env python3
"""
YOLO12 Training Script

Train YOLO12 object detection models with configurable hyperparameters.
Supports CUDA, MPS (Apple Silicon), and CPU training.

Usage:
    python src/train.py --config configs/platforms/m4_16gb_memory_safe
    python src/train.py --model yolo12n --epochs 100 --batch 16
    python src/train.py --model yolo12n --device mps  # Apple Silicon
    python src/train.py --platform m4_16gb_memory_safe  # New platform flag
"""

import argparse
import yaml
import os
import sys
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO

# Add configs to path for config loader
sys.path.insert(0, str(Path(__file__).parent.parent / 'configs'))
from config_loader import load_training_config, validate_config


def detect_device():
    """
    Automatically detect the best available device for training.
    
    Returns:
        str: Device string ('cuda', 'mps', or 'cpu')
    """
    try:
        import torch
        
        # Check for CUDA
        if torch.cuda.is_available():
            device = 'cuda'
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
            print(f"🟢 CUDA detected: {gpu_name} ({gpu_mem} GB)")
            return device
        
        # Check for MPS (Apple Silicon)
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print("🍎 Apple Silicon MPS detected")
            return 'mps'
        
    except ImportError:
        pass
    
    print("💻 Using CPU (no GPU available)")
    return 'cpu'


def setup_output_dirs(output_dir):
    """Create output directories for weights and logs."""
    weight_dir = Path(output_dir)
    log_dir = Path('outputs/logs')
    weight_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    return weight_dir, log_dir


def train(config, args):
    """Main training function."""
    # Override config with command line args
    if args.model:
        config['model'] = args.model
    if args.epochs:
        config['epochs'] = args.epochs
    if args.batch:
        config['batch'] = args.batch
    if args.imgsz:
        config['imgsz'] = args.imgsz
    if args.data:
        config['data_config'] = args.data
    if args.device:
        config['device'] = args.device
    
    # Setup output directories
    output_dir = config.get('output_dir', 'outputs/weights')
    weight_dir, log_dir = setup_output_dirs(output_dir)
    
    # Auto-detect device if not specified
    device = config.get('device', 'auto')
    if device == 'auto':
        device = detect_device()
        config['device'] = device
    
    # Print device info
    print(f"Device: {device}")
    
    # Validate config and show warnings
    warnings = validate_config(config)
    for w in warnings:
        print(f"⚠ {w}")
    
    # Initialize model
    model_name = config.get('model', 'yolo12n.pt')
    print(f"\n{'='*60}")
    print(f"YOLO12 Training")
    print(f"{'='*60}")
    print(f"Model: {model_name}")
    print(f"Epochs: {config.get('epochs', 100)}")
    print(f"Batch Size: {config.get('batch', 16)}")
    print(f"Image Size: {config.get('imgsz', 640)}")
    print(f"Data Config: {config.get('data_config', 'configs/dataset.yaml')}")
    print(f"{'='*60}\n")
    
    # Load or create model
    if os.path.exists(model_name):
        model = YOLO(model_name)
        print(f"Loaded existing model: {model_name}")
    else:
        model = YOLO(f'{model_name}.pt' if not model_name.endswith('.pt') else model_name)
        print(f"Initialized new model: {model_name}")
    
    # Build training arguments
    train_args = {
        'data': config.get('data_config', 'configs/dataset.yaml'),
        'epochs': config.get('epochs', 100),
        'batch': config.get('batch', 16),
        'imgsz': config.get('imgsz', 640),
        'device': config.get('device', 'auto'),
        'lr0': config.get('lr0', 0.0015),
        'lrf': config.get('lrf', 0.1),
        'momentum': config.get('momentum', 0.937),
        'weight_decay': config.get('weight_decay', 0.0005),
        'warmup_epochs': config.get('warmup_epochs', 4.0),
        'warmup_momentum': config.get('warmup_momentum', 0.8),
        'warmup_bias_lr': config.get('warmup_bias_lr', 0.1),
        'optimizer': config.get('optimizer', 'SGD'),
        'hsv_h': config.get('hsv_h', 0.015),
        'hsv_s': config.get('hsv_s', 0.7),
        'hsv_v': config.get('hsv_v', 0.4),
        'degrees': config.get('degrees', 0.0),
        'translate': config.get('translate', 0.1),
        'scale': config.get('scale', 0.5),
        'shear': config.get('shear', 0.0),
        'perspective': config.get('perspective', 0.0),
        'flipud': config.get('flipud', 0.0),
        'fliplr': config.get('fliplr', 0.5),
        'mosaic': config.get('mosaic', 1.0),
        'mixup': config.get('mixup', 0.0),
        'patience': config.get('patience', 50),
        'save_period': config.get('save_period', 10),
        'workers': config.get('workers', 8),
        'seed': config.get('seed', 42),
        'amp': config.get('amp', True),
        'project': './outputs/train',
        'name': f"{config.get('model', 'yolo')}_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'exist_ok': True,
        'cache': config.get('cache', False),
    }
    
    # Add optional close_mosaic for memory-safe training
    if 'close_mosaic' in config:
        train_args['close_mosaic'] = config['close_mosaic']
    
    # Train the model
    print("Starting training...\n")
    
    try:
        results = model.train(**train_args)
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise
    
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"{'='*60}")
    print(f"Best weights: {results.save_dir}/weights/best.pt")
    print(f"Last weights: {results.save_dir}/weights/last.pt")
    print(f"Results CSV: {results.save_dir}/results.csv")
    print(f"{'='*60}\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Train YOLO12 object detection model')
    parser.add_argument('--config', type=str, default='configs/yolo12_config.yaml',
                        help='Path to training configuration file (or platform name, e.g. m4_16gb_memory_safe)')
    parser.add_argument('--data', type=str, default='configs/dataset.yaml',
                        help='Path to dataset configuration file')
    parser.add_argument('--model', type=str, default=None,
                        help='Model variant (yolo12n, yolo12s, yolo12m, yolo12l, yolo12x, yolo11n)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=None,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=None,
                        help='Input image size')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda, mps, cpu, or auto)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume training from checkpoint')
    parser.add_argument('--platform', type=str, default=None,
                        help='Platform config name (m4_16gb_memory_safe, colab, etc.)')
    
    args = parser.parse_args()
    
    # Load configuration with platform support
    if args.platform:
        config = load_training_config(platform=args.platform)
    elif args.config:
        # Check if it's a platform name (not a path)
        if not '/' in args.config and not '.yaml' in args.config:
            config = load_training_config(platform=args.config)
        else:
            config = load_training_config(config_path=args.config)
    else:
        config = {}
    
    # Start training
    train(config, args)


if __name__ == '__main__':
    main()