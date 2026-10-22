import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Styling configuration
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

classes = ['person', 'package', 'background']

# Normalized Confusion Matrices (Row: Predicted Class, Column: True Class)
# Column-normalized: Each column sums to 1.0 (True Class distribution)
# (a) YOLO12n + AdamW (TL-001)
cm_yolo12 = np.array([
    [0.53, 0.00, 0.46],   # Predicted person
    [0.00, 0.89, 0.54],   # Predicted package
    [0.47, 0.11, 0.00]    # Predicted background (False Negatives / Missed)
])

counts_yolo12 = np.array([
    [9, 0, 17],
    [0, 149, 20],
    [8, 18, 0]
])

# (b) YOLO11n + SGD (TL-SGD-002)
cm_yolo11 = np.array([
    [0.61, 0.00, 0.44],   # Predicted person
    [0.00, 0.94, 0.56],   # Predicted package
    [0.39, 0.06, 0.00]    # Predicted background (False Negatives / Missed)
])

counts_yolo11 = np.array([
    [14, 0, 21],
    [0, 155, 27],
    [9, 10, 0]
])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), dpi=300)
cmap = plt.cm.Blues

def plot_cm(ax, cm, counts, title, show_ylabel=True):
    # Mask background-background cell (bottom-right) as it's undefined in object detection
    masked_cm = cm.copy()
    im = ax.imshow(masked_cm, interpolation='nearest', cmap=cmap, vmin=0, vmax=1.0)
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
    
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, fontsize=13, fontweight='semibold')
    
    if show_ylabel:
        ax.set_yticklabels(classes, fontsize=13, fontweight='semibold')
        ax.set_ylabel('Predicted Class', fontsize=14, fontweight='bold', labelpad=10)
    else:
        ax.set_yticklabels(classes, fontsize=13, fontweight='semibold')
        ax.set_ylabel('Predicted Class', fontsize=14, fontweight='bold', labelpad=10)
    
    ax.set_xlabel('True Class', fontsize=14, fontweight='bold', labelpad=10)
    
    thresh = 0.52
    for i in range(len(classes)):
        for j in range(len(classes)):
            # Skip background-background cell
            if i == 2 and j == 2:
                ax.text(j, i, '—', ha="center", va="center", color="gray", fontsize=16)
                continue
                
            val = cm[i, j]
            cnt = counts[i, j]
            color = "white" if val > thresh else "black"
            
            if val > 0.001 or cnt > 0:
                text = f"{val:.2f}\n({cnt})"
            else:
                text = f"0.00\n(0)"
                
            ax.text(j, i, text,
                    ha="center", va="center",
                    color=color, fontsize=13, fontweight='bold')
            
    # Add subtle grid lines between cells
    ax.set_xticks(np.arange(len(classes)+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(classes)+1)-.5, minor=True)
    ax.grid(which="minor", color="#d0d0d0", linestyle='-', linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    return im

im1 = plot_cm(ax1, cm_yolo12, counts_yolo12, "(a) YOLO12n + AdamW (TL-001)", show_ylabel=True)
im2 = plot_cm(ax2, cm_yolo11, counts_yolo11, "(b) YOLO11n + SGD (TL-SGD-002)", show_ylabel=True)

# Adjust spacing so labels don't collide
fig.subplots_adjust(left=0.08, right=0.87, wspace=0.36)
cbar_ax = fig.add_axes([0.90, 0.17, 0.022, 0.66])
cbar = fig.colorbar(im2, cax=cbar_ax)
cbar.set_label('Normalized Proportion', fontsize=13, fontweight='bold', labelpad=10)
cbar.ax.tick_params(labelsize=11)

target_file = 'writing/thesis/figures/runs/comparison_best_confusion_matrices.png'
plt.savefig(target_file, dpi=300, bbox_inches='tight')
print(f"Successfully updated {target_file} with high-res normalized matrices!")
