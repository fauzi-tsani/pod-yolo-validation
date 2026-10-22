#!/usr/bin/env python3
"""
Analyze Training Results

Generates comprehensive analysis of YOLO training results including:
- Metrics plots (losses, mAP, precision/recall)
- Performance summary
- Training recommendations
- Comparison with benchmarks

Usage:
    python scripts/analyze_results.py --path ./outputs/train/yolo12_train_*
    python scripts/analyze_results.py --auto  # Auto-find latest run
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json
from datetime import datetime


def find_latest_training(base_path="./outputs/train"):
    """Find the most recent training run."""
    train_dirs = list(Path(base_path).glob("yolo12_train_*"))
    if not train_dirs:
        # Try Colab path
        train_dirs = list(Path("/content/objectDetectionYolo12/runs/detect/outputs/train").glob("yolo12_train_*"))
    
    if not train_dirs:
        return None
    
    return max(train_dirs, key=lambda d: d.stat().st_mtime)


def load_results(results_path):
    """Load training results from CSV."""
    df = pd.read_csv(results_path)
    return df


def calculate_metrics(df):
    """Calculate key performance metrics."""
    metrics = {
        'total_epochs': len(df),
        'best_epoch': int(df['metrics/mAP50(B)'].idxmax()) + 1,
        'best_mAP50': float(df['metrics/mAP50(B)'].max()),
        'best_mAP50_95': float(df.loc[df['metrics/mAP50(B)'].idxmax(), 'metrics/mAP50-95(B)']),
        'final_mAP50': float(df.iloc[-1]['metrics/mAP50(B)']),
        'final_mAP50_95': float(df.iloc[-1]['metrics/mAP50-95(B)']),
        'avg_box_loss': float(df['train/box_loss'].mean()),
        'avg_cls_loss': float(df['train/cls_loss'].mean()),
        'final_precision': float(df.iloc[-1]['metrics/precision(B)']),
        'final_recall': float(df.iloc[-1]['metrics/recall(B)']),
    }
    
    # Calculate improvement
    if len(df) > 10:
        first_10_mAP = df['metrics/mAP50(B)'].iloc[:10].mean()
        last_10_mAP = df['metrics/mAP50(B)'].iloc[-10:].mean()
        metrics['improvement'] = last_10_mAP - first_10_mAP
    else:
        metrics['improvement'] = 0
    
    return metrics


def create_analysis_plots(df, output_dir):
    """Create comprehensive analysis plots."""
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(f'YOLO12 Training Analysis - {len(df)} Epochs', fontsize=16, fontweight='bold')
    
    # Plot 1: Training Losses
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(df['epoch'], df['train/box_loss'], label='box_loss', linewidth=2, color='red')
    ax1.plot(df['epoch'], df['train/cls_loss'], label='cls_loss', linewidth=2, color='orange')
    ax1.plot(df['epoch'], df['train/dfl_loss'], label='dfl_loss', linewidth=2, color='brown')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Losses')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: mAP Metrics
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50', linewidth=2, color='green')
    ax2.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95', linewidth=2, color='lime')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('mAP')
    ax2.set_title('Validation mAP Metrics')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Mark best epoch
    best_idx = df['metrics/mAP50(B)'].idxmax()
    ax2.scatter([df.loc[best_idx, 'epoch']], [df.loc[best_idx, 'metrics/mAP50(B)']], 
                color='red', s=100, zorder=5, label=f'Best: Epoch {int(best_idx)+1}')
    ax2.legend()
    
    # Plot 3: Precision & Recall
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(df['epoch'], df['metrics/precision(B)'], label='Precision', linewidth=2, color='blue')
    ax3.plot(df['epoch'], df['metrics/recall(B)'], label='Recall', linewidth=2, color='purple')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Score')
    ax3.set_title('Precision & Recall')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: mAP Trend (Moving Average)
    ax4 = plt.subplot(2, 3, 4)
    window = min(10, len(df)//5)
    if window > 1:
        mAP50_ma = df['metrics/mAP50(B)'].rolling(window=window).mean()
        mAP50_95_ma = df['metrics/mAP50-95(B)'].rolling(window=window).mean()
        ax4.plot(df['epoch'], mAP50_ma, label=f'mAP50 (MA{window})', linewidth=2, color='green')
        ax4.plot(df['epoch'], mAP50_95_ma, label=f'mAP50-95 (MA{window})', linewidth=2, color='lime')
    else:
        ax4.plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50', linewidth=2, color='green')
        ax4.plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95', linewidth=2, color='lime')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('mAP')
    ax4.set_title(f'mAP Trend (Moving Average)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Learning Rate
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(df['epoch'], df['lr/pg0'], label='Learning Rate', linewidth=2, color='darkblue')
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('LR')
    ax5.set_title('Learning Rate Schedule')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Performance Summary
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    metrics = calculate_metrics(df)
    summary_text = f"""
    Training Summary
    ════════════════
    
    Total Epochs: {metrics['total_epochs']}
    Best Epoch: {metrics['best_epoch']}
    
    Best Performance:
    • mAP50: {metrics['best_mAP50']:.4f}
    • mAP50-95: {metrics['best_mAP50_95']:.4f}
    
    Final Performance:
    • mAP50: {metrics['final_mAP50']:.4f}
    • mAP50-95: {metrics['final_mAP50_95']:.4f}
    • Precision: {metrics['final_precision']:.4f}
    • Recall: {metrics['final_recall']:.4f}
    
    Average Losses:
    • Box: {metrics['avg_box_loss']:.4f}
    • Class: {metrics['avg_cls_loss']:.4f}
    
    Improvement: {metrics['improvement']:+.4f}
    """
    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save plots
    plot_file = output_dir / "training_analysis.png"
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"Analysis plot saved: {plot_file}")
    
    return plot_file


def generate_recommendations(metrics):
    """Generate training recommendations based on metrics."""
    recommendations = []
    
    # Check mAP performance
    if metrics['best_mAP50'] < 0.3:
        recommendations.append("⚠️ Low mAP50 (<0.3): Consider training longer or checking data quality")
    elif metrics['best_mAP50'] < 0.5:
        recommendations.append("🟡 Moderate mAP50 (0.3-0.5): Training is progressing, continue monitoring")
    elif metrics['best_mAP50'] < 0.7:
        recommendations.append("✅ Good mAP50 (0.5-0.7): Model is performing well")
    else:
        recommendations.append("🎉 Excellent mAP50 (>0.7): Production-ready performance!")
    
    # Check precision-recall balance
    if metrics['final_precision'] > 0.8 and metrics['final_recall'] < 0.5:
        recommendations.append("⚠️ High precision, low recall: Model is too conservative, lower confidence threshold")
    elif metrics['final_precision'] < 0.5 and metrics['final_recall'] > 0.8:
        recommendations.append("⚠️ Low precision, high recall: Model detects too many false positives")
    
    # Check improvement
    if metrics['improvement'] < 0:
        recommendations.append("⚠️ Performance degraded: Model may be overfitting, consider early stopping")
    elif metrics['improvement'] < 0.05:
        recommendations.append("🟡 Slow improvement: Consider reducing learning rate or adding augmentation")
    else:
        recommendations.append("✅ Good improvement trend: Continue training")
    
    # Check losses
    if metrics['avg_box_loss'] > 1.5:
        recommendations.append("⚠️ High box loss: Check annotation quality or increase training data")
    
    return recommendations


def export_summary(metrics, recommendations, output_dir):
    """Export analysis summary to JSON and text files."""
    # JSON summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'metrics': metrics,
        'recommendations': recommendations
    }
    
    json_file = output_dir / "analysis_summary.json"
    with open(json_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"JSON summary saved: {json_file}")
    
    # Text summary
    text_file = output_dir / "analysis_summary.txt"
    with open(text_file, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("YOLO12 Training Analysis Summary\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("Key Metrics:\n")
        for key, value in metrics.items():
            if isinstance(value, float):
                f.write(f"  {key}: {value:.4f}\n")
            else:
                f.write(f"  {key}: {value}\n")
        
        f.write("\nRecommendations:\n")
        for rec in recommendations:
            f.write(f"  {rec}\n")
        
        f.write("\n" + "=" * 60 + "\n")
    
    print(f"Text summary saved: {text_file}")
    
    return json_file, text_file


def main():
    parser = argparse.ArgumentParser(description='Analyze YOLO training results')
    parser.add_argument('--path', type=str, default=None,
                        help='Path to training run directory')
    parser.add_argument('--auto', action='store_true',
                        help='Auto-find latest training run')
    args = parser.parse_args()
    
    # Find training results
    if args.path:
        train_dir = Path(args.path)
    elif args.auto:
        train_dir = find_latest_training()
    else:
        train_dir = find_latest_training("./outputs/train")
    
    if not train_dir:
        print("❌ No training results found!")
        print("Expected location: ./outputs/train/yolo12_train_*")
        return 1
    
    print(f"Analyzing training run: {train_dir.name}")
    
    # Load results
    results_file = train_dir / "results.csv"
    if not results_file.exists():
        print(f"❌ Results file not found: {results_file}")
        return 1
    
    df = load_results(results_file)
    print(f"Loaded {len(df)} epochs of training data")
    
    # Calculate metrics
    metrics = calculate_metrics(df)
    
    # Create plots
    create_analysis_plots(df, train_dir)
    
    # Generate recommendations
    recommendations = generate_recommendations(metrics)
    
    # Export summary
    export_summary(metrics, recommendations, train_dir)
    
    # Print summary to console
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)
    print(f"Best mAP50: {metrics['best_mAP50']:.4f} (Epoch {metrics['best_epoch']})")
    print(f"Final mAP50: {metrics['final_mAP50']:.4f}")
    print(f"Improvement: {metrics['improvement']:+.4f}")
    print("\nRecommendations:")
    for rec in recommendations:
        print(f"  {rec}")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
