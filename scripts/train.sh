#!/bin/bash
# YOLO12 Training Workflow Script
#
# Usage:
#   ./scripts/train.sh setup      - Create required directories
#   ./scripts/train.sh train      - Run training
#   ./scripts/train.sh validate   - Run validation
#   ./scripts/train.sh inference  - Run inference
#   ./scripts/train.sh export     - Export model
#   ./scripts/train.sh all        - Run full pipeline
#   ./scripts/train.sh help       - Show this help

set -e

# Configuration
MODEL=""              # Empty = use platform default
EPOCHS=100
BATCH=16
IMGSZ=640
DATA_CONFIG="configs/dataset.yaml"
TRAIN_CONFIG=""       # Empty = use platform default
WEIGHTS_DIR="outputs/weights"
PLATFORM="default"  # default, m4_16gb_memory_safe, colab, etc.

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_header() {
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Create required directories
setup() {
    print_header "Setting up directories"
    
    mkdir -p data/images/train
    mkdir -p data/images/val
    mkdir -p data/images/test
    mkdir -p data/labels/train
    mkdir -p data/labels/val
    mkdir -p data/labels/test
    mkdir -p outputs/weights
    mkdir -p outputs/logs
    mkdir -p outputs/validation
    mkdir -p outputs/predictions
    mkdir -p outputs/export
    
    print_success "Directory structure created"
}

# Run training
train() {
    print_header "Starting Training"

    # Parse --platform argument
    while [[ $# -gt 0 ]]; do
        case $1 in
            --platform)
                PLATFORM="$2"
                shift 2
                ;;
            --model) MODEL="$2"; shift 2 ;;
            --epochs) EPOCHS="$2"; shift 2 ;;
            --batch) BATCH="$2"; shift 2 ;;
            --imgsz) IMGSZ="$2"; shift 2 ;;
            --data) DATA_CONFIG="$2"; shift 2 ;;
            --config) TRAIN_CONFIG="$2"; shift 2 ;;
            *) shift ;;
        esac
    done

    # Run training
    TRAIN_CMD="python src/train.py --data \"$DATA_CONFIG\""
    
    # Use platform config if specified
    if [ -n "$PLATFORM" ]; then
        TRAIN_CMD="$TRAIN_CMD --platform \"$PLATFORM\""
    elif [ -n "$TRAIN_CONFIG" ]; then
        TRAIN_CMD="$TRAIN_CMD --config \"$TRAIN_CONFIG\""
    fi
    
    [ -n "$EPOCHS" ] && TRAIN_CMD="$TRAIN_CMD --epochs \"$EPOCHS\""
    [ -n "$BATCH" ] && TRAIN_CMD="$TRAIN_CMD --batch \"$BATCH\""
    [ -n "$IMGSZ" ] && TRAIN_CMD="$TRAIN_CMD --imgsz \"$IMGSZ\""

    echo "Platform: $PLATFORM"
    echo "Data Config: $DATA_CONFIG"
    echo ""
    
    echo "============================================================"
    echo "Training Command:"
    echo "  $TRAIN_CMD"
    echo "============================================================"
    echo ""

    eval $TRAIN_CMD

    print_success "Training completed"
}

# Run validation
validate() {
    print_header "Starting Validation"
    
    # Find latest weights
    if [ -z "$1" ]; then
        WEIGHTS=$(ls -t outputs/weights/best.pt 2>/dev/null | head -1)
        if [ -z "$WEIGHTS" ]; then
            print_error "No weights found in outputs/weights/"
            exit 1
        fi
    else
        WEIGHTS="$1"
    fi
    
    echo "Using weights: $WEIGHTS"
    echo ""
    
    python src/validate.py \
        --model "$WEIGHTS" \
        --data "$DATA_CONFIG"
    
    print_success "Validation completed"
}

# Run inference
inference() {
    print_header "Starting Inference"
    
    SOURCE="${1:-data/images/val}"
    
    # Find latest weights if not specified
    if [ -z "$2" ]; then
        WEIGHTS=$(ls -t outputs/weights/best.pt 2>/dev/null | head -1)
        if [ -z "$WEIGHTS" ]; then
            print_error "No weights found in outputs/weights/"
            exit 1
        fi
    else
        WEIGHTS="$2"
    fi
    
    echo "Source: $SOURCE"
    echo "Weights: $WEIGHTS"
    echo ""
    
    python src/inference.py \
        --model "$WEIGHTS" \
        --source "$SOURCE" \
        --save
    
    print_success "Inference completed"
}

# Export model
export_model() {
    print_header "Exporting Model"
    
    FORMAT="${1:-onnx}"
    
    # Find latest weights
    if [ -z "$2" ]; then
        WEIGHTS=$(ls -t outputs/weights/best.pt 2>/dev/null | head -1)
        if [ -z "$WEIGHTS" ]; then
            print_error "No weights found in outputs/weights/"
            exit 1
        fi
    else
        WEIGHTS="$2"
    fi
    
    echo "Format: $FORMAT"
    echo "Weights: $WEIGHTS"
    echo ""
    
    python src/export.py \
        --model "$WEIGHTS" \
        --format "$FORMAT"
    
    print_success "Export completed"
}

# Run full pipeline
run_all() {
    print_header "Running Full Pipeline"
    
    setup
    echo ""
    train "$@"
    echo ""
    validate
    echo ""
    inference
    echo ""
    export_model onnx
    
    print_success "Full pipeline completed"
}

# Show help
show_help() {
    echo "YOLO12 Training Workflow"
    echo ""
    echo "Usage: $0 <command> [options]"
    echo ""
    echo "Commands:"
    echo "  setup       Create required directories"
    echo "  train       Run training"
    echo "              Options: --model, --epochs, --batch, --imgsz, --data, --config"
    echo "  validate    Run validation"
    echo "              Options: [weights_path]"
    echo "  inference   Run inference"
    echo "              Options: [source] [weights_path]"
    echo "  export      Export model"
    echo "              Options: [format] [weights_path]"
    echo "  analyze     Analyze training results"
    echo "              Options: [training_run_path]"
    echo "  all         Run full pipeline (setup -> train -> validate -> inference -> export)"
    echo "  help        Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 setup"
    echo "  $0 train --model yolo12n --epochs 100"
    echo "  $0 validate outputs/weights/best.pt"
    echo "  $0 inference data/images/val"
    echo "  $0 export onnx"
    echo "  $0 all --model yolo12s --epochs 200"
    echo ""
    echo "Platform Options:"
    echo "  --platform m4_16gb_memory_safe   - M4 16GB memory-safe (workers=0, AdamW, YOLO12n)"
    echo "  --platform m4_16gb_memory_safe_yolo11  - M4 16GB memory-safe (YOLO11n)"
    echo "  --platform colab                 - Colab GPU (YOLO12n)"
    echo "  --platform colab_yolo11          - Colab GPU (YOLO11n)"
    echo ""
    echo "Examples:"
    echo "  $0 train --platform m4_16gb_memory_safe --epochs 200"
    echo "  $0 train --platform colab --epochs 100"
}

# Main command handler
case "${1:-help}" in
    setup)
        setup
        ;;
    train)
        shift
        train "$@"
        ;;
    validate)
        shift
        validate "$@"
        ;;
    inference)
        shift
        inference "$@"
        ;;
    export)
        shift
        export_model "$@"
        ;;
    analyze)
        shift
        analyze "$@"
        ;;
    all)
        shift
        run_all "$@"
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        print_error "Unknown command: $1"
        show_help
        exit 1
        ;;
esac
