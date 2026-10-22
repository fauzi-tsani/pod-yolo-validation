package com.pod.detector

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import androidx.core.graphics.createBitmap
import androidx.core.graphics.scale
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

class PodDetector(
    context: Context,
    modelAssetName: String = "pod_yolo11n.onnx",
    private val confidenceThreshold: Float = 0.25f,
    private val iouThreshold: Float = 0.50f,
) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputSize = 640
    private val labels: List<String> = context.assets.open("labels.txt").bufferedReader().readLines()
        .asSequence()
        .map { it.trim() }
        .filter { it.isNotEmpty() }
        .toList()

    init {
        val modelBytes = context.assets.open(modelAssetName).readBytes()
        session = env.createSession(modelBytes)
    }

    fun detect(bitmap: Bitmap): PodResult {
        val scale = min(inputSize.toFloat() / bitmap.width, inputSize.toFloat() / bitmap.height)
        val resizedWidth = (bitmap.width * scale).toInt()
        val resizedHeight = (bitmap.height * scale).toInt()
        val dx = (inputSize - resizedWidth) / 2f
        val dy = (inputSize - resizedHeight) / 2f

        val input = letterbox(bitmap, resizedWidth, resizedHeight)
        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(input),
            longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()),
        )

        val output = session.run(mapOf(session.inputNames.first() to tensor)).use { results ->
            results[0].value
        }
        tensor.close()

        val rawDetections = parseOutput(output, bitmap.width, bitmap.height, scale, dx, dy)
        val detections = nonMaxSuppression(rawDetections)

        val personConfidence = detections.asSequence()
            .filter { it.label == "person" }
            .maxOfOrNull { it.confidence }
        val packageConfidence = detections.asSequence()
            .filter { it.label == "package" }
            .maxOfOrNull { it.confidence }

        val isValid = (personConfidence != null) && (packageConfidence != null)
        val message = when {
            isValid -> "Valid POD: person ${(personConfidence!! * 100).toInt()}%, package ${(packageConfidence!! * 100).toInt()}%"
            (personConfidence == null) && (packageConfidence == null) -> "Invalid POD: no person or package detected"
            personConfidence == null -> "Invalid POD: package detected, person missing"
            else -> "Invalid POD: person detected, package missing"
        }

        return PodResult(
            isValid = isValid,
            message = message,
            detections = detections,
            personConfidence = personConfidence,
            packageConfidence = packageConfidence,
        )
    }

    private fun letterbox(bitmap: Bitmap, resizedWidth: Int, resizedHeight: Int): FloatArray {
        val resized = bitmap.scale(resizedWidth, resizedHeight, filter = true)
        val pixels = IntArray(inputSize * inputSize)
        val padded = createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        val canvas = android.graphics.Canvas(padded)
        canvas.drawColor(android.graphics.Color.rgb(114, 114, 114))
        canvas.drawBitmap(resized, ((inputSize - resizedWidth) / 2f), ((inputSize - resizedHeight) / 2f), null)
        padded.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        val input = FloatArray(3 * inputSize * inputSize)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            val r = ((pixel shr 16) and 0xFF) / 255f
            val g = ((pixel shr 8) and 0xFF) / 255f
            val b = (pixel and 0xFF) / 255f
            input[i] = r
            input[(inputSize * inputSize) + i] = g
            input[(2 * inputSize * inputSize) + i] = b
        }
        return input
    }

    @Suppress("UNCHECKED_CAST")
    private fun parseOutput(
        output: Any,
        originalWidth: Int,
        originalHeight: Int,
        scale: Float,
        dx: Float,
        dy: Float,
    ): List<Detection> {
        val array = output as Array<Array<FloatArray>>
        val tensor = array[0]
        val detections = mutableListOf<Detection>()

        val rows: Int
        val attrs: Int
        val valueAt: (Int, Int) -> Float

        if (tensor.size < tensor[0].size) {
            attrs = tensor.size
            rows = tensor[0].size
            valueAt = { row, attr -> tensor[attr][row] }
        } else {
            rows = tensor.size
            attrs = tensor[0].size
            valueAt = { row, attr -> tensor[row][attr] }
        }

        val classCount = attrs - 4
        for (row in 0 until rows) {
            var bestClass = -1
            var bestScore = 0f
            for (classIndex in 0 until classCount) {
                val score = valueAt(row, classIndex + 4)
                if (score > bestScore) {
                    bestScore = score
                    bestClass = classIndex
                }
            }

            if ((bestScore < confidenceThreshold) || (bestClass !in labels.indices)) continue

            val cx = valueAt(row, 0)
            val cy = valueAt(row, 1)
            val w = valueAt(row, 2)
            val h = valueAt(row, 3)

            val x1 = ((cx - w / 2f - dx) / scale).coerceIn(0f, originalWidth.toFloat())
            val y1 = ((cy - h / 2f - dy) / scale).coerceIn(0f, originalHeight.toFloat())
            val x2 = ((cx + w / 2f - dx) / scale).coerceIn(0f, originalWidth.toFloat())
            val y2 = ((cy + h / 2f - dy) / scale).coerceIn(0f, originalHeight.toFloat())

            detections.add(
                Detection(
                    label = labels[bestClass],
                    confidence = bestScore,
                    box = RectF(x1, y1, x2, y2)
                )
            )
        }

        return detections
    }

    private fun nonMaxSuppression(detections: List<Detection>): List<Detection> {
        val selected = mutableListOf<Detection>()
        val candidates = detections.asSequence()
            .sortedByDescending { it.confidence }
            .toMutableList()

        while (candidates.isNotEmpty()) {
            val best = candidates.removeAt(0)
            selected.add(best)
            candidates.removeAll { it.label == best.label && iou(it.box, best.box) > iouThreshold }
        }

        return selected
    }

    private fun iou(a: RectF, b: RectF): Float {
        val left = max(a.left, b.left)
        val top = max(a.top, b.top)
        val right = min(a.right, b.right)
        val bottom = min(a.bottom, b.bottom)
        val intersection = max(0f, right - left) * max(0f, bottom - top)
        val union = a.width() * a.height() + b.width() * b.height() - intersection
        return if (union <= 0f) 0f else intersection / union
    }

    override fun close() {
        session.close()
    }
}
