package com.pod.detector

import android.graphics.RectF

data class Detection(
    val label: String,
    val confidence: Float,
    val box: RectF
)

data class PodResult(
    val isValid: Boolean,
    val message: String,
    val detections: List<Detection>,
    val personConfidence: Float?,
    val packageConfidence: Float?
)
