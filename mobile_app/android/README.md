# POD Detector Android App

This is a native Android app for the driver delivery-flow:

1. The courier opens the app and sees today's delivery tasks, ordered by route
   sequence (Stop 1, Stop 2, ...).
2. Tapping a task opens its detail page. Until the courier taps **Arrived**, the
   capture buttons stay locked.
3. After arriving, the courier captures POD proof via camera photo, gallery photo,
   or video.
4. The app runs the local YOLO model on-device.
5. The result is valid only when both `person` and `package` are detected.
6. A valid capture unlocks **Confirm Delivery**, which marks the task completed.

Photos are corrected for EXIF rotation before detection, so results are never shown sideways.

---

## Material 3 UI

- The app uses the Material 3 (Material Components) theme
  `Theme.Material3.DayNight.NoActionBar` with a custom teal palette defined in
  `res/values/colors.xml`.
- All buttons are `MaterialButton` variants (primary / tonal / outlined, defined in
  `res/values/styles.xml` + `res/layout/btn_*.xml`), and task rows use
  `MaterialCardView`.
- The Android manifest keeps `@style/AppTheme`; the activity base class remains
  `ComponentActivity` (no AppCompat needed with the Material3 theme).

---

## Academic Verification Features

### On-Device Inference (Defense Critical)
- **No Cloud Dependency**: All detection runs locally via ONNX Runtime v1.20.0
- **Real-time Bounding Boxes**: Camera feed shows detection with confidence scores
- **Academic Validation**: Use `demo_phone.jpeg` in thesis to demonstrate:
  - Native APK execution (not video playback)
  - On-device rendering of bounding boxes
  - Confidence scores displayed in UI

### Technical Specifications
|| Component | Specification | Defense Reference |
|-----------|---------------|-------------------|
| Model | YOLO11n (optimized for speed) | Defense Slide 23 |
| Inference Engine | ONNX Runtime Android v1.20.0 | Defense Slide 24 |
| Confidence | Threshold 0.25 (bottleneck optimization) | Chapter 4, Section 4.3 |
| Classes | `person`, `package` (binary detection) | Figure 3.1 |
| Validation | `valid = person_detected ∧ package_detected` | Chapter 3, Methodology |

### Defense Rebuttal Ready
When questioned "How do we verify real-time device execution?" reference Figure X (demo_phone.jpeg) which shows:
- Native Android UI with detection results
- Real-time confidence score overlay
- No external video source (proves on-device inference)

---

## Task Flow

- **Task list** (home): route-ordered deliveries from `files/tasks.json`, each with a
  status chip (`Pending` / `Arrived` / `Completed`). Seeded with 4 sample Bandung
  tasks on first run.
- **Task detail**: customer, order, address, and status. **Arrive** unlocks capture.
- **Capture**: take a photo, pick from gallery, or scan a video; live detection is
  available too. A valid POD shows **Confirm Delivery**.
- **Confirm Delivery**: marks the task `Completed` in `files/tasks.json` and returns
  to the task list.

---

## Video Features

- **Use Video** (task detail / capture): pick a video from the gallery. The app samples frames
  every ~500 ms (max 300 frames), runs detection on each, and reports the strongest
  valid POD frame (shown with bounding boxes) plus a validation message.
- **Live Detection** (capture screen): toggles real-time detection on the camera
  stream via CameraX `ImageAnalysis`. Bounding boxes and a validity message update
  continuously as the camera is pointed at the scene. `Stop Live Detect` returns to
  the normal capture flow. Video frames are rotated to the device orientation before
  being displaying.

---

## Video Result Page

Video results open on their own page (`Video Result`) with the annotated best frame,
the validation message, and a `Back` button. They never share the photo result area.
Photo captures still show inline on the capture screen.

---

## Capture History

- **History** (home screen, `History` button): every capture — camera photo, gallery photo, and video
  scan — is recorded with its validation result.
- Rows show a thumbnail, type (Photo/Video), validity (green `Valid` / red `Invalid`),
  and timestamp. Tapping a row opens it on its own result page.
- Stored in the app files as `capture_history.json` + thumbnail JPEGs in
  `files/history_thumbs/`, so history survives app restarts.

---

## Model Choice

The default mobile target is `YOLO11n` because the project research shows it is the fastest on-device candidate. The app keeps the model as an asset, so you can replace it with `YOLO12n Transfer` if you decide person recall is more important than speed.

**Default checkpoint used by the export script:**

```bash
outputs/training-runs/yolo11n-colab-20260519/weights/best.pt
```

---

## Export Model

From the repository root:

```bash
python scripts/export_mobile_model.py
```

This creates:

```bash
mobile_app/android/app/src/main/assets/pod_yolo11n.onnx
```

To use another model:

```bash
python scripts/export_mobile_model.py \
  --model outputs/transfer_learning/yolo12_training_with_transfer_results/weights/best.pt \
  --output mobile_app/android/app/src/main/assets/pod_yolo11n.onnx
```

---

## Open In Android Studio

Open this folder:

```bash
mobile_app/android
```

Then sync Gradle and run on a physical Android device. A real device is recommended because the flow depends on camera capture and on-device inference.

---

## Build Output (ABI Split)

`app/build.gradle` configures an ABI split so debug builds only bundle `arm64-v8a`
(modern phones), keeping the APK under Telegram's 50 MB upload limit:

```bash
./gradlew :app:assembleDebug
# outputs/app/build/outputs/apk/debug/app-arm64-v8a-debug.apk
```

If you need to support 32-bit or emulator targets (x86), adjust the `splits.abi`
block in `app/build.gradle`.

---

## Current POD Rule

The current validation logic is intentionally simple:

```text
valid = person_detected && package_detected
```

The app uses:

- confidence threshold: `0.25`
- IoU threshold: `0.50`
- labels: `person`, `package`

The low confidence threshold follows the project notes because person detection is the bottleneck.

---

## Important Files

- `app/src/main/java/com/pod/detector/MainActivity.kt` - multi-screen UI (task list / task detail / capture / result pages / history), camera capture, EXIF rotation, video scanning, live detection
- `app/src/main/java/com/pod/detector/DeliveryTask.kt` - task model + `DeliveryTaskStore` (persists to `files/tasks.json`)
- `app/src/main/java/com/pod/detector/CaptureHistory.kt` - persistent capture history (JSON index + thumbnails)
- `app/src/main/java/com/pod/detector/PodDetector.kt` - ONNX Runtime inference and YOLO post-processing
- `app/src/main/assets/labels.txt` - class labels
- `app/src/main/assets/pod_yolo11n.onnx` - exported model asset, generated by the export script

---

## For Defense Presentation

### Demo Phone Reference (Figure X)
The `demo_phone.jpeg` in `thesis/figures/` is the key image for defense questions:

1. **Location**: `/Users/fauzizharfan/qwenProjects/objectDetectionYolo12/writing/thesis/figures/demo_phone.jpeg`
2. **LaTeX Reference**: Uses label `fig:demo-phone` in `chapters/03_methodology.tex`
3. **Caption**: "On-device YOLO12 inference demonstration showing real-time object detection via ONNX Runtime on Android platform"
4. **Defense Answer Starter**: *"As shown in Figure X, the application runs native on Android with real-time bounding box visualization, proving entirely on-device execution without cloud dependency."*

### Key Technical Points for Q&A

| Question | Prepared Answer |
|----------|-----------------|
| "Is this real-time device inference?" | Reference Figure X showing native UI with confidence scores |
| "How do you prevent cheating?" | ONNX Runtime Android asset, no external video |
| "What about false positives?" | Threshold 0.25, IoU 0.50, dual-class requirement |
| "Show hardware validation" | Apple M4 16GB memory-safe configuration documented |