#!/usr/bin/env python3
"""
Quick training metrics visualization with TensorBoard support
"""
import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path
import glob

def find_latest_results():
    """Find the most recent training results file."""
    # Check current folder first
    results_paths = list(Path('./outputs/train').glob('**/results.csv'))
    
    # Also check old location
    old_paths = list(Path('/opt/homebrew/runs/detect/outputs/train').glob('**/results.csv'))
    results_paths.extend(old_paths)
    
    if not results_paths:
        return None
    
    # Get most recently modified
    return max(results_paths, key=lambda p: p.stat().st_mtime)


def main():
    # Find latest results file
    results_path = find_latest_results()
    
    if not results_path:
        print("No training results found!")
        print("Expected location: ./outputs/train/*/results.csv")
        sys.exit(1)
    
    print(f"Loading results from: {results_path}")
    df = pd.read_csv(results_path)
    
    if df.empty:
        print("Results file is empty!")
        sys.exit(1)
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('YOLO12n Training Progress - Epoch {}/{}'.format(len(df), 200), fontsize=16)
    
    # Plot 1: Losses
    ax1 = axes[0, 0]
    ax1.plot(df['epoch'], df['train/box_loss'], label='box_loss', linewidth=2)
    ax1.plot(df['epoch'], df['train/cls_loss'], label='cls_loss', linewidth=2)
    ax1.plot(df['epoch'], df['train/dfl_loss'], label='dfl_loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Losses')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: mAP metrics
    ax2 = axes[0, 1]
    ax2.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50', linewidth=2, color='green')
    ax2.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95', linewidth=2, color='orange')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('mAP')
    ax2.set_title('Validation Metrics')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Precision & Recall
    ax3 = axes[1, 0]
    ax3.plot(df['epoch'], df['metrics/precision(B)'], label='Precision', linewidth=2, color='blue')
    ax3.plot(df['epoch'], df['metrics/recall(B)'], label='Recall', linewidth=2, color='red')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Score')
    ax3.set_title('Precision & Recall')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Learning Rate
    ax4 = axes[1, 1]
    ax4.plot(df['epoch'], df['lr/pg0'], label='LR Group 0', linewidth=2)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Learning Rate')
    ax4.set_title('Learning Rate Schedule')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    output_dir = results_path.parent
    output_file = output_dir / "training_plot.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {output_file}")
    
    # Show latest metrics
    print(f"\n{'='*60}")
    print(f"Latest Epoch: {len(df)}/200")
    print(f"{'='*60}")
    latest = df.iloc[-1]
    print(f"box_loss:   {latest['train/box_loss']:.4f}")
    print(f"cls_loss:   {latest['train/cls_loss']:.4f}")
    print(f"dfl_loss:   {latest['train/dfl_loss']:.4f}")
    print(f"mAP50:      {latest['metrics/mAP50(B)']:.4f}")
    print(f"mAP50-95:   {latest['metrics/mAP50-95(B)']:.4f}")
    print(f"Precision:  {latest['metrics/precision(B)']:.4f}")
    print(f"Recall:     {latest['metrics/recall(B)']:.4f}")
    print(f"{'='*60}")
    
    # TensorBoard info
    tb_dir = output_dir / "tensorboard"
    if tb_dir.exists():
        print(f"\nTensorBoard logs: {tb_dir}")
        print(f"Run: tensorboard --logdir {tb_dir}")
    
    plt.show()


if __name__ == "__main__":
    main()
