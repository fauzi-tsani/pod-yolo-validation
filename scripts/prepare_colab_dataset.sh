#!/bin/bash
# Prepare Dataset for Google Colab Upload
# Creates a zip file with images and labels for easy upload to Colab

set -e

echo "============================================================"
echo "Prepare Dataset for Google Colab"
echo "============================================================"

# Configuration
DATASET_NAME="yolo12_dataset"
OUTPUT_DIR="./colab_uploads"
ZIP_FILE="${DATASET_NAME}.zip"

# Create output directory
rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

echo "Creating dataset structure..."

# Copy dataset structure
mkdir -p "$OUTPUT_DIR/data/images"
mkdir -p "$OUTPUT_DIR/data/labels"
mkdir -p "$OUTPUT_DIR/configs"
mkdir -p "$OUTPUT_DIR/scripts"

# Copy merged labels (person + package)
if [ -d "data/labels/merged" ]; then
    echo "  - Copying merged labels..."
    cp -r data/labels/merged "$OUTPUT_DIR/data/labels/"
fi

# Copy images
if [ -d "data/images/to_annotate" ]; then
    echo "  - Copying images..."
    cp -r data/images/to_annotate "$OUTPUT_DIR/data/images/"
fi

# Copy config files
echo "  - Copying config files..."
cp configs/dataset.yaml "$OUTPUT_DIR/configs/"
cp configs/classes.txt "$OUTPUT_DIR/configs/"
cp configs/yolo12_config.yaml "$OUTPUT_DIR/configs/" 2>/dev/null || true

# Copy training scripts
echo "  - Copying training scripts..."
cp src/train.py "$OUTPUT_DIR/scripts/" 2>/dev/null || true
cp scripts/prepare_colab_data.py "$OUTPUT_DIR/prepare_data.py" 2>/dev/null || true

# Create Colab-ready dataset.yaml
cat > "$OUTPUT_DIR/data/dataset.yaml" << EOF
# YOLO12 Dataset - Colab Ready
path: ./data
train: images/train
val: images/val
test: images/test

names:
  0: person
  1: package

nc: 2
EOF

# Create zip file
echo ""
echo "Creating zip file: $ZIP_FILE..."
cd "$OUTPUT_DIR"
zip -r "../$ZIP_FILE" . 
cd ..

# Show results
echo ""
echo "============================================================"
echo "Dataset Ready for Colab!"
echo "============================================================"
echo "Zip file: $(pwd)/$ZIP_FILE"
echo "Size: $(du -h "$ZIP_FILE" | cut -f1)"
echo ""
echo "Upload to Google Colab:"
echo "  1. Go to https://colab.research.google.com/"
echo "  2. Upload $ZIP_FILE to Files panel"
echo "  3. Run: unzip -q $ZIP_FILE"
echo "  4. Run: python prepare_data.py"
echo "  5. Start training: !./scripts/train.sh train --platform colab"
echo "============================================================"

# Cleanup
rm -rf "$OUTPUT_DIR"
