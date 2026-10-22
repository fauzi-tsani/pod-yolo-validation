package com.pod.detector

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

enum class TaskStatus(val json: String, val label: String, val colorArgb: Int) {
    PENDING("pending", "Pending", 0xFFB45309.toInt()),
    ARRIVED("arrived", "Arrived", 0xFF2563EB.toInt()),
    COMPLETED("completed", "Completed", 0xFF166534.toInt());

    companion object {
        fun from(value: String): TaskStatus = values().firstOrNull { it.json == value } ?: PENDING
    }
}

data class DeliveryTask(
    val id: Long,
    val sequence: Int,
    val customerName: String,
    val address: String,
    val orderNumber: String,
    val status: TaskStatus,
)

class DeliveryTaskStore(context: Context) {
    private val file = File(context.filesDir, "tasks.json")

    fun all(): List<DeliveryTask> {
        seedIfNeeded()
        return try {
            val array = JSONArray(file.readText())
            (0 until array.length()).map { parse(array.getJSONObject(it)) }
                .sortedBy { it.sequence }
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun updateStatus(id: Long, status: TaskStatus) {
        val tasks = all().map { if (it.id == id) it.copy(status = status) else it }
        save(tasks)
    }

    private fun seedIfNeeded() {
        if (file.exists()) return
        val now = System.currentTimeMillis()
        val samples = listOf(
            DeliveryTask(now + 1, 1, "Budi Santoso", "Jl. Melati No. 12, Bandung", "INV-10421", TaskStatus.PENDING),
            DeliveryTask(now + 2, 2, "Sari Wulandari", "Jl. Kenanga No. 45, Bandung", "INV-10422", TaskStatus.PENDING),
            DeliveryTask(now + 3, 3, "Andi Pratama", "Jl. Mawar No. 3, Cimahi", "INV-10423", TaskStatus.PENDING),
            DeliveryTask(now + 4, 4, "Rina Kusuma", "Jl. Anggrek No. 8, Bandung", "INV-10424", TaskStatus.PENDING),
        )
        save(samples)
    }

    private fun save(tasks: List<DeliveryTask>) {
        val array = JSONArray()
        tasks.forEach { task ->
            array.put(
                JSONObject().apply {
                    put("id", task.id)
                    put("sequence", task.sequence)
                    put("customerName", task.customerName)
                    put("address", task.address)
                    put("orderNumber", task.orderNumber)
                    put("status", task.status.json)
                }
            )
        }
        file.writeText(array.toString())
    }

    private fun parse(json: JSONObject): DeliveryTask = DeliveryTask(
        id = json.getLong("id"),
        sequence = json.getInt("sequence"),
        customerName = json.getString("customerName"),
        address = json.getString("address"),
        orderNumber = json.optString("orderNumber", ""),
        status = TaskStatus.from(json.optString("status", "pending")),
    )
}
