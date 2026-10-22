package com.pod.detector

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.max
import kotlin.math.min

data class CaptureRecord(
    val id: Long,
    val timestamp: Long,
    val type: String,
    val isValid: Boolean,
    val message: String,
    val thumbnailPath: String,
)

class CaptureHistory(context: Context) {
    private val recordsFile = File(context.filesDir, "capture_history.json")
    private val thumbDirectory = File(context.filesDir, "history_thumbs").apply { mkdirs() }

    fun add(record: CaptureRecord) {
        val records = all().toMutableList()
        records.add(0, record)
        save(records)
    }

    fun all(): List<CaptureRecord> {
        if (!recordsFile.exists()) return emptyList()
        return try {
            val array = JSONArray(recordsFile.readText())
            (0 until array.length()).map { parse(array.getJSONObject(it)) }
                .sortedByDescending { it.timestamp }
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun saveThumbnail(bitmap: Bitmap, id: Long): String {
        val target = File(thumbDirectory, "thumb_$id.jpg")
        val maxEdge = 512
        val ratio = min(1f, maxEdge.toFloat() / max(bitmap.width, bitmap.height))
        val scaled = if (ratio >= 1f) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(
                bitmap,
                (bitmap.width * ratio).toInt(),
                (bitmap.height * ratio).toInt(),
                true,
            )
        }
        target.outputStream().use { scaled.compress(Bitmap.CompressFormat.JPEG, 80, it) }
        if (scaled !== bitmap) scaled.recycle()
        return target.absolutePath
    }

    private fun save(records: List<CaptureRecord>) {
        val array = JSONArray()
        records.forEach { record ->
            array.put(
                JSONObject().apply {
                    put("id", record.id)
                    put("timestamp", record.timestamp)
                    put("type", record.type)
                    put("isValid", record.isValid)
                    put("message", record.message)
                    put("thumbnailPath", record.thumbnailPath)
                }
            )
        }
        recordsFile.writeText(array.toString())
    }

    private fun parse(json: JSONObject): CaptureRecord = CaptureRecord(
        id = json.getLong("id"),
        timestamp = json.getLong("timestamp"),
        type = json.optString("type", "photo"),
        isValid = json.optBoolean("isValid", false),
        message = json.optString("message", ""),
        thumbnailPath = json.getString("thumbnailPath"),
    )
}