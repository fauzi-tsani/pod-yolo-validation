#!/bin/bash
# Google Colab Setup and Training Script for Transfer Learning
# 
# This script sets up the environment and runs transfer learning
# from COCO-pretrained YOLO models on Google Colab.
#
# Usage in Colab:
#   !bash scripts/run_transfer_learning_colab.sh --model yolo11n --epochs 100
#   !bash scripts/run_transfer_learning_colab.sh --model yolo12n --epochs 100

set -e

# Parse arguments
MODEL="yolo11n"
EPOCHS=100
BATCH=16

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch)
            BATCH="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

echo "============================================================"
echo "Transfer Learning on Google Colab"
echo "============================================================"
echo "Model: $MODEL"
echo "Epochs: $EPOCHS"
echo "Batch Size: $BATCH"
echo "============================================================"

# Step 1: Check GPU
echo ""
echo "Step 1: Checking GPU..."
echo "============================================================"
!nvidia-smi -L || echo "No GPU detected, please enable GPU in Runtime → Change runtime type → GPU"

# Step 2: Clone repository (if not already cloned)
echo ""
echo "Step 2: Setting up repository..."
echo "============================================================"
if [ ! -d "objectDetectionYolo12" ]; then
    !git clone https://github.com/fauzi-tsani/objectDetectionYolo12.git
    cd objectDetectionYolo12
else
    cd objectDetectionYolo12
    echo "Repository already exists, skipping clone"
fi

# Step 3: Install dependencies
echo ""
echo "Step 3: Installing dependencies..."
echo "============================================================"
!pip install ultralytics pandas numpy pillow tqdm matplotlib seaborn -q

# Step 4: Upload dataset
echo ""
echo "Step 4: Upload your dataset..."
echo "============================================================"
echo "Please upload yolo12_dataset.zip using the Files panel"
echo "Or run the following in a separate cell:"
echo "  from google.colab import files"
echo "  uploaded = files.upload()"
echo ""
echo "Waiting for dataset upload..."

# Check if dataset exists
if [ ! -f "yolo12_dataset.zip" ]; then
    echo "⚠️ yolo12_dataset.zip not found!"
    echo "Please upload it and re-run this script."
    exit 1
fi

# Step 5: Prepare dataset
echo ""
echo "Step 5: Preparing dataset..."
echo "============================================================"
!unzip -q yolo12_dataset.zip -d data/
!python prepare_data.py

# Step 6: Run transfer learning
echo ""
echo "Step 6: Starting Transfer Learning Training..."
echo "============================================================"

if [ "$MODEL" == "yolo11n" ]; then
    !python scripts/transfer_learning_coco.py \
        --model $MODEL \
        --epochs $EPOCHS \
        --batch $BATCH \
        --data configs/dataset.yaml \
        --output outputs/transfer_learning
elif [ "$MODEL" == "yolo12n" ] || [ "$MODEL" == "yolo12s" ] || [ "$MODEL" == "yolo12m" ]; then
    !python scripts/transfer_learning_coco_yolo12.py \
        --model $MODEL \
        --epochs $EPOCHS \
        --batch $BATCH \
        --data configs/dataset.yaml \
        --output outputs/transfer_learning_yolo12
else
    echo "Unknown model: $MODEL"
    exit 1
fi

# Step 7: Show results
echo ""
echo "============================================================"
echo "Training Complete!"
echo "============================================================"
echo ""
echo "Results saved to: outputs/transfer_learning/"
echo ""
echo "To download results:"
echo "  from google.colab import files"
echo "  files.download('outputs/transfer_learning/*/weights/best.pt')"
echo ""
echo "To view training metrics:"
echo "  import pandas as pd"
echo "  results = pd.read_csv('outputs/transfer_learning/*/results.csv')"
echo "  print(results.tail())"
echo "============================================================"
