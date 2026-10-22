# Model Weights & Exported Assets

This directory contains the fine-tuned model checkpoints and exported ONNX models for Proof-of-Delivery (POD) handover validation.

## Included Models

| Model | Format | Resolution | Size | Target Class | Notes |
|---|---|---|---|---|---|
| `best.pt` | PyTorch Checkpoint | 640x640 | ~5.3 MB | `person`, `package` | Top fine-tuned weights (mAP50 = 0.741) |
| `best.onnx` | ONNX Graph | 640x640 | ~10 MB | `person`, `package` | Standard ONNX export with dynamic/static axes |

## Mobile App Deployment
For the native Android app, the ONNX model is bundled inside:
```
mobile_app/android/app/src/main/assets/pod_yolo11n.onnx
```
This model runs offline using the **ONNX Runtime Android API** (`com.microsoft.onnxruntime:onnxruntime-android:1.20.0`) on mobile CPU or NNAPI/NPU.

## Re-exporting ONNX Models
To export from a newly trained `.pt` checkpoint to ONNX:
```bash
python scripts/export_mobile_model.py
```
Or using the pipeline script:
```bash
./scripts/train.sh export onnx
```
