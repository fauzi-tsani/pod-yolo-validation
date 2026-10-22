package com.pod.detector

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.drawable.GradientDrawable
import android.media.ExifInterface
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.io.InputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.min

class MainActivity : ComponentActivity() {
    private lateinit var root: LinearLayout
    private lateinit var taskListScreen: LinearLayout
    private lateinit var taskDetailScreen: LinearLayout
    private lateinit var captureScreen: LinearLayout
    private lateinit var detailScreen: LinearLayout
    private lateinit var historyScreen: LinearLayout

    private lateinit var taskListContainer: LinearLayout
    private lateinit var historyButton: MaterialButton

    private lateinit var taskDetailBackButton: MaterialButton
    private lateinit var taskDetailName: TextView
    private lateinit var taskDetailAddress: TextView
    private lateinit var taskDetailOrder: TextView
    private lateinit var taskDetailStatus: TextView
    private lateinit var taskDetailRule: TextView
    private lateinit var arriveButton: MaterialButton
    private lateinit var startCaptureButton: MaterialButton
    private lateinit var startVideoButton: MaterialButton
    private lateinit var taskConfirmButton: MaterialButton

    private lateinit var previewView: PreviewView
    private lateinit var resultImage: ImageView
    private lateinit var statusText: TextView
    private lateinit var captureButton: MaterialButton
    private lateinit var galleryButton: MaterialButton
    private lateinit var liveButton: MaterialButton
    private lateinit var captureBackButton: MaterialButton
    private lateinit var captureConfirmButton: MaterialButton
    private lateinit var captureRetakeButton: MaterialButton

    private lateinit var detailBackButton: MaterialButton
    private lateinit var detailTitle: TextView
    private lateinit var detailImage: ImageView
    private lateinit var detailStatus: TextView
    private lateinit var detailConfirmButton: MaterialButton
    private lateinit var detailRetakeButton: MaterialButton

    private lateinit var historyBackButton: MaterialButton
    private lateinit var historyList: LinearLayout

    private lateinit var cameraExecutor: ExecutorService
    private lateinit var analysisExecutor: ExecutorService
    private var imageCapture: ImageCapture? = null
    private var detector: PodDetector? = null
    private lateinit var history: CaptureHistory
    private lateinit var taskStore: DeliveryTaskStore
    @Volatile private var liveDetectionEnabled = false
    private var currentScreen: View? = null
    private var previousScreen: View? = null
    private var selectedTask: DeliveryTask? = null
    private var hasValidCapture = false

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            previewView.visibility = View.GONE
            resultImage.visibility = View.GONE
            statusText.setText(R.string.camera_permission_required)
            statusText.setTextColor(Color.rgb(185, 28, 28))
            showScreen(captureScreen)
        }
    }

    private val galleryLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent(),
    ) { uri ->
        uri?.let { detectGalleryImage(it) }
    }

    private val videoLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent(),
    ) { uri ->
        uri?.let { processGalleryVideo(it) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableFullscreen()
        cameraExecutor = Executors.newSingleThreadExecutor()
        analysisExecutor = Executors.newSingleThreadExecutor()
        history = CaptureHistory(this)
        taskStore = DeliveryTaskStore(this)
        buildUi()

        try {
            detector = PodDetector(this)
        } catch (_: Exception) {
            statusText.setText(R.string.model_not_ready)
            captureButton.isEnabled = false
            galleryButton.isEnabled = false
            liveButton.isEnabled = false
            startCaptureButton.isEnabled = false
            startVideoButton.isEnabled = false
        }
    }

    private fun buildUi() {
        root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(getColor(R.color.m3_background))
        }
        buildTaskListScreen()
        buildTaskDetailScreen()
        buildCaptureScreen()
        buildDetailScreen()
        buildHistoryScreen()

        root.addView(taskListScreen)
        root.addView(taskDetailScreen)
        root.addView(captureScreen)
        root.addView(detailScreen)
        root.addView(historyScreen)
        setContentView(root)
        applySystemBarInsets(root)
        showTaskList()
    }

    private fun applySystemBarInsets(view: View) {
        ViewCompat.setOnApplyWindowInsetsListener(view) { v, insets ->
            val statusBar = insets.getInsets(WindowInsetsCompat.Type.statusBars())
            val navBar = insets.getInsets(WindowInsetsCompat.Type.navigationBars())
            v.setPadding(0, statusBar.top, 0, navBar.bottom)
            insets
        }
    }

    private fun enableFullscreen() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        WindowInsetsControllerCompat(window, window.decorView).apply {
            hide(WindowInsetsCompat.Type.systemBars())
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
    }

    private fun materialButton(layoutRes: Int, textRes: Int, listener: () -> Unit): MaterialButton =
        (layoutInflater.inflate(layoutRes, null, false) as MaterialButton).apply {
            setText(textRes)
            setOnClickListener { listener() }
        }

    private fun buildTaskListScreen() {
        historyButton = materialButton(R.layout.btn_tonal, R.string.history_button) { showHistory() }

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(16, 16, 16, 8)
            addView(
                TextView(this@MainActivity).apply {
                    setText(R.string.app_name)
                    textSize = 20f
                    setTextColor(getColor(R.color.m3_on_surface))
                },
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            )
            addView(historyButton)
        }

        val subtitle = TextView(this).apply {
            setText(R.string.task_list_subtitle)
            textSize = 14f
            setTextColor(getColor(R.color.m3_on_surface_variant))
            setPadding(16, 0, 16, 8)
        }

        taskListContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        val scroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        }
        scroll.addView(taskListContainer)

        taskListScreen = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(topBar)
            addView(subtitle)
            addView(scroll)
        }
    }

    private fun renderTaskList() {
        taskListContainer.removeAllViews()
        val tasks = taskStore.all()
        val hint = TextView(this).apply {
            text = "Valid POD requires both destination and deliverer in frame"
            textSize = 13f
            setTextColor(getColor(R.color.m3_on_surface_variant))
            setPadding(dp(16), dp(4), dp(16), dp(12))
        }
        taskListContainer.addView(hint)

        if (tasks.isEmpty()) {
            taskListContainer.addView(
                TextView(this).apply {
                    text = "No deliveries yet"
                    gravity = Gravity.CENTER
                    setPadding(dp(24), dp(40), dp(24), dp(40))
                    setTextColor(getColor(R.color.m3_on_surface_variant))
                }
            )
            return
        }

        tasks.forEach { task ->
            taskListContainer.addView(buildTaskRow(task))
        }
    }

    private fun buildTaskRow(task: DeliveryTask): View {
        val seqChip = TextView(this).apply {
            text = "Stop ${task.sequence}"
            textSize = 12f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            background = GradientDrawable().apply {
                cornerRadius = dp(8).toFloat()
                setColor(task.status.colorArgb)
            }
            setPadding(dp(10), dp(4), dp(10), dp(4))
        }

        val name = TextView(this).apply {
            text = task.customerName
            textSize = 17f
            setTextColor(getColor(R.color.m3_on_surface))
        }
        val address = TextView(this).apply {
            text = task.address
            textSize = 13f
            setTextColor(getColor(R.color.m3_on_surface_variant))
        }
        val order = TextView(this).apply {
            text = "Order: ${task.orderNumber}"
            textSize = 12f
            setTextColor(getColor(R.color.m3_outline))
        }

        val right = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(seqChip)
            addView(
                name,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(8) }
            )
            addView(
                address,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(2) }
            )
            addView(
                order,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(6) }
            )
        }

        val card = MaterialCardView(this).apply {
            radius = dp(16).toFloat()
            cardElevation = dp(2).toFloat()
            isClickable = true
            setOnClickListener { openTaskDetail(task) }
        }
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(16))
            addView(right)
        }
        card.addView(content)
        return card.apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { marginStart = dp(16); marginEnd = dp(16); topMargin = dp(6); bottomMargin = dp(6) }
        }
    }

    private fun buildTaskDetailScreen() {
        taskDetailBackButton = materialButton(R.layout.btn_tonal, R.string.back) { showTaskList() }

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(8, 8, 16, 8)
            addView(taskDetailBackButton)
            addView(
                TextView(this@MainActivity).apply {
                    text = "Delivery Detail"
                    textSize = 18f
                    gravity = Gravity.CENTER
                    setTextColor(getColor(R.color.m3_on_surface))
                },
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            )
        }

        taskDetailName = TextView(this).apply {
            textSize = 20f
            setTextColor(getColor(R.color.m3_on_surface))
        }
        taskDetailOrder = TextView(this).apply {
            textSize = 13f
            setTextColor(getColor(R.color.m3_outline))
        }
        taskDetailAddress = TextView(this).apply {
            textSize = 15f
            setTextColor(getColor(R.color.m3_on_surface_variant))
        }
        taskDetailStatus = TextView(this).apply {
            textSize = 14f
            gravity = Gravity.CENTER
            setPadding(dp(12), dp(8), dp(12), dp(8))
        }

        val info = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(16))
            addView(taskDetailName)
            addView(taskDetailOrder)
            addView(taskDetailAddress)
            addView(taskDetailStatus, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(12) })
        }

        val infoCard = MaterialCardView(this).apply {
            radius = dp(16).toFloat()
            cardElevation = dp(2).toFloat()
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { marginStart = dp(16); marginEnd = dp(16) }
        }
        infoCard.addView(info)

        taskDetailRule = TextView(this).apply {
            textSize = 13f
            setTextColor(getColor(R.color.m3_on_surface_variant))
            setPadding(dp(24), dp(8), dp(24), dp(8))
        }

        arriveButton = materialButton(R.layout.btn_primary, R.string.arrive_button) { onArrive() }
        startCaptureButton = materialButton(R.layout.btn_primary, R.string.capture_pod) { openPodCaptureFlow() }
        startVideoButton = materialButton(R.layout.btn_tonal, R.string.use_video) { videoLauncher.launch("video/*") }
        taskConfirmButton = materialButton(R.layout.btn_primary, R.string.confirm_delivery) { confirmDelivery() }

        val actions = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(8), dp(16), dp(24))
            addView(
                arriveButton,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(6) }
            )
            addView(
                startCaptureButton,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(6) }
            )
            addView(
                startVideoButton,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(6) }
            )
            addView(
                taskConfirmButton,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(6) }
            )
        }

        val scrollBody = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        }
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(infoCard)
            addView(taskDetailRule)
            addView(actions)
        }
        scrollBody.addView(body)

        taskDetailScreen = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(topBar)
            addView(scrollBody)
        }
    }

    private fun openTaskDetail(task: DeliveryTask) {
        previousScreen = currentScreen
        selectedTask = task
        hasValidCapture = false
        renderTaskDetail()
        showScreen(taskDetailScreen)
    }

    private fun renderTaskDetail() {
        val task = selectedTask ?: return showTaskList()
        taskDetailName.text = task.customerName
        taskDetailOrder.text = "Order: ${task.orderNumber}"
        taskDetailAddress.text = task.address
        taskDetailStatus.text = task.status.label
        taskDetailStatus.setTextColor(task.status.colorArgb)

        val arrived = task.status == TaskStatus.ARRIVED
        val pending = task.status == TaskStatus.PENDING
        val completed = task.status == TaskStatus.COMPLETED

        arriveButton.visibility = if (pending) View.VISIBLE else View.GONE
        startCaptureButton.isEnabled = arrived
        startVideoButton.isEnabled = arrived
        taskConfirmButton.isEnabled = arrived && hasValidCapture

        when {
            pending -> taskDetailRule.setText(R.string.pod_rule_hint)
            arrived && !hasValidCapture -> taskDetailRule.text = "Arrived. Capture proof of delivery to confirm this stop."
            arrived && hasValidCapture -> taskDetailRule.text = "Valid POD captured. Confirm delivery to complete this stop."
            completed -> taskDetailRule.text = "Delivery completed."
            else -> taskDetailRule.setText(R.string.pod_rule_hint)
        }
    }

    private fun onArrive() {
        val task = selectedTask ?: return
        taskStore.updateStatus(task.id, TaskStatus.ARRIVED)
        selectedTask = task.copy(status = TaskStatus.ARRIVED)
        renderTaskDetail()
    }

    private fun confirmDelivery() {
        val task = selectedTask ?: return
        taskStore.updateStatus(task.id, TaskStatus.COMPLETED)
        selectedTask = task.copy(status = TaskStatus.COMPLETED)
        Toast.makeText(this, "Delivery ${task.orderNumber} completed", Toast.LENGTH_LONG).show()
        hasValidCapture = false
        stopLiveDetection()
        showTaskList()
    }

    private fun showTaskList() {
        previousScreen = currentScreen
        renderTaskList()
        showScreen(taskListScreen)
    }

    private fun buildCaptureScreen() {
        captureBackButton = materialButton(R.layout.btn_tonal, R.string.home_back) {
            stopLiveDetection()
            showScreen(taskDetailScreen)
        }

        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1.35f,
            )
        }

        resultImage = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            setBackgroundColor(getColor(R.color.m3_surface_variant))
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
        }

        statusText = TextView(this).apply {
            setText(R.string.pod_rule_hint)
            setTextColor(Color.rgb(20, 28, 38))
            textSize = 14f
            gravity = Gravity.CENTER
            setPadding(24, 16, 24, 16)
        }

        captureButton = materialButton(R.layout.btn_primary, R.string.take_photo) { capturePod() }
        galleryButton = materialButton(R.layout.btn_tonal, R.string.select_gallery) { galleryLauncher.launch("image/*") }

        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(
                captureButton,
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(8) }
            )
            addView(
                galleryButton,
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            )
        }

        liveButton = materialButton(R.layout.btn_outlined, R.string.start_live) { toggleLiveDetection() }

        captureConfirmButton = materialButton(R.layout.btn_primary, R.string.confirm_delivery) { confirmDelivery() }
        captureRetakeButton = materialButton(R.layout.btn_tonal, R.string.retake) {
            hasValidCapture = false
            showPreview()
        }

        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 8, 24, 24)
            addView(row)
            addView(
                liveButton,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(8) }
            )
            addView(
                captureRetakeButton,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(8) }
            )
            addView(
                captureConfirmButton,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(8) }
            )
        }

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(8, 8, 8, 8)
            addView(captureBackButton)
        }

        captureScreen = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(topBar)
            addView(previewView)
            addView(resultImage)
            addView(statusText)
            addView(controls)
        }
    }

    private fun showPreview() {
        previewView.visibility = View.VISIBLE
        resultImage.visibility = View.GONE
        statusText.setText(R.string.pod_rule_hint)
        statusText.setTextColor(Color.rgb(20, 28, 38))
        captureConfirmButton.visibility = View.GONE
        captureRetakeButton.visibility = View.GONE
        setControlsEnabled(true)
    }

    private fun showResult(annotated: Bitmap, message: String, valid: Boolean) {
        resultImage.setImageBitmap(annotated)
        resultImage.visibility = View.VISIBLE
        previewView.visibility = View.GONE
        statusText.text = message
        statusText.setTextColor(if (valid) Color.rgb(22, 101, 52) else Color.rgb(185, 28, 28))
        setControlsEnabled(true)
        if (selectedTask?.status == TaskStatus.ARRIVED) {
            captureRetakeButton.visibility = View.VISIBLE
            captureConfirmButton.visibility = if (valid) View.VISIBLE else View.GONE
        }
    }

    private fun setControlsEnabled(enabled: Boolean) {
        captureButton.isEnabled = enabled
        galleryButton.isEnabled = enabled
        liveButton.isEnabled = enabled
    }

    private fun buildDetailScreen() {
        detailBackButton = materialButton(R.layout.btn_tonal, R.string.back) { showScreen(previousScreen ?: taskListScreen) }

        detailTitle = TextView(this).apply {
            textSize = 18f
            gravity = Gravity.CENTER
            setTextColor(getColor(R.color.m3_on_surface))
        }

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(8, 8, 8, 8)
            addView(detailBackButton)
            addView(
                detailTitle,
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            )
        }

        detailImage = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            setBackgroundColor(getColor(R.color.m3_surface_variant))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        }

        detailStatus = TextView(this).apply {
            textSize = 18f
            gravity = Gravity.CENTER
            setPadding(24, 20, 24, 20)
        }

        detailConfirmButton = materialButton(R.layout.btn_primary, R.string.confirm_delivery) { confirmDelivery() }
        detailRetakeButton = materialButton(R.layout.btn_tonal, R.string.retake) {
            showScreen(captureScreen)
            showPreview()
        }

        val actions = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(dp(16), dp(4), dp(16), dp(24))
            addView(
                detailRetakeButton,
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(8) }
            )
            addView(
                detailConfirmButton,
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            )
        }

        detailScreen = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(topBar)
            addView(detailImage)
            addView(detailStatus)
            addView(actions)
        }
    }

    private fun buildHistoryScreen() {
        historyBackButton = materialButton(R.layout.btn_tonal, R.string.back) { showScreen(previousScreen ?: taskListScreen) }

        val title = TextView(this).apply {
            setText(R.string.history_title)
            textSize = 18f
            gravity = Gravity.CENTER
            setTextColor(getColor(R.color.m3_on_surface))
        }

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(8, 8, 8, 8)
            addView(historyBackButton)
            addView(
                title,
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            )
        }

        historyList = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        val scroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        }
        scroll.addView(historyList)

        historyScreen = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(topBar)
            addView(scroll)
        }
    }

    private fun showScreen(screen: View) {
        listOf(taskListScreen, taskDetailScreen, captureScreen, detailScreen, historyScreen).forEach { it.visibility = View.GONE }
        screen.visibility = View.VISIBLE
        currentScreen = screen
    }

    private fun showDetail(title: String, bitmap: Bitmap, message: String, valid: Boolean) {
        previousScreen = currentScreen
        detailTitle.text = title
        detailImage.setImageBitmap(bitmap)
        detailStatus.text = message
        detailStatus.setTextColor(if (valid) Color.rgb(22, 101, 52) else Color.rgb(185, 28, 28))
        showScreen(detailScreen)
    }

    private fun showHistory() {
        previousScreen = currentScreen
        historyList.removeAllViews()
        val records = history.all()
        if (records.isEmpty()) {
            historyList.addView(
                TextView(this).apply {
                    setText(R.string.no_captures)
                    textSize = 16f
                    gravity = Gravity.CENTER
                    setPadding(24, 40, 24, 40)
                    setTextColor(getColor(R.color.m3_on_surface_variant))
                },
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                )
            )
        } else {
            records.forEach { record ->
                historyList.addView(buildHistoryRow(record))
            }
        }
        showScreen(historyScreen)
    }

    private fun buildHistoryRow(record: CaptureRecord): View {
        val thumbnail = BitmapFactory.decodeFile(record.thumbnailPath)
        val thumbView = ImageView(this).apply {
            layoutParams = LinearLayout.LayoutParams(dp(96), dp(96))
            scaleType = ImageView.ScaleType.CENTER_CROP
            setBackgroundColor(getColor(R.color.m3_surface_variant))
            if (thumbnail != null) setImageBitmap(thumbnail)
        }

        val typeLabel = if (record.type == "video") R.string.video_type else R.string.photo_type
        val rowTitle = TextView(this).apply {
            text = "${getString(typeLabel)} \u00b7 ${if (record.isValid) "Valid" else "Invalid"}"
            textSize = 16f
            setTextColor(if (record.isValid) Color.rgb(22, 101, 52) else Color.rgb(185, 28, 28))
        }
        val rowSub = TextView(this).apply {
            text = record.message
            textSize = 13f
            setTextColor(getColor(R.color.m3_on_surface_variant))
        }
        val rowDate = TextView(this).apply {
            text = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.getDefault()).format(Date(record.timestamp))
            textSize = 12f
            setTextColor(getColor(R.color.m3_outline))
        }
        val texts = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(rowTitle)
            addView(rowSub, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(2) })
            addView(rowDate, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(2) })
        }

        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            isClickable = true
            setPadding(dp(16), dp(12), dp(16), dp(12))
            addView(thumbView)
            addView(
                texts,
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                    marginStart = dp(12)
                }
            )
            setOnClickListener { openRecordDetail(record) }
        }

        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(row)
        }
    }

    private fun openRecordDetail(record: CaptureRecord) {
        val bitmap = BitmapFactory.decodeFile(record.thumbnailPath)
        if (bitmap == null) return
        val title = if (record.type == "video") R.string.video_result_title else R.string.photo_result_title
        showDetail(getString(title), bitmap, record.message, record.isValid)
    }

    private fun recordCapture(type: String, valid: Boolean, message: String, annotated: Bitmap) {
        val id = System.currentTimeMillis()
        val thumbPath = history.saveThumbnail(annotated, id)
        history.add(CaptureRecord(id, id, type, valid, message, thumbPath))
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun openPodCaptureFlow() {
        previewView.visibility = View.VISIBLE
        resultImage.visibility = View.GONE
        statusText.setText(R.string.pod_rule_hint)
        statusText.setTextColor(Color.rgb(20, 28, 38))
        captureConfirmButton.visibility = View.GONE
        captureRetakeButton.visibility = View.GONE
        setControlsEnabled(true)

        previousScreen = currentScreen
        showScreen(captureScreen)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener(
            {
                val cameraProvider = cameraProviderFuture.get()
                val preview = Preview.Builder().build().also {
                    it.surfaceProvider = previewView.surfaceProvider
                }

                imageCapture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()

                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(640, 640))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                analysis.setAnalyzer(analysisExecutor, analysisAnalyzer)

                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageCapture,
                    analysis
                )
            },
            ContextCompat.getMainExecutor(this)
        )
    }

    private val analysisAnalyzer = ImageAnalysis.Analyzer { imageProxy ->
        if (!liveDetectionEnabled || detector == null) {
            imageProxy.close()
            return@Analyzer
        }
        try {
            val frame = imageProxy.toBitmap()
            val rotation = imageProxy.imageInfo.rotationDegrees
            val result = detector!!.detect(frame)
            val displayed = rotateBitmap(drawDetections(frame, result), rotation)
            runOnUiThread {
                resultImage.setImageBitmap(displayed)
                statusText.text = result.message
                statusText.setTextColor(
                    if (result.isValid) Color.rgb(22, 101, 52) else Color.rgb(185, 28, 28)
                )
            }
        } catch (_: Exception) {
            // Skip malformed frame.
        } finally {
            imageProxy.close()
        }
    }

    private fun toggleLiveDetection() {
        if (detector == null) return
        liveDetectionEnabled = !liveDetectionEnabled
        liveButton.setText(if (liveDetectionEnabled) R.string.stop_live else R.string.start_live)
        statusText.setText(if (liveDetectionEnabled) R.string.live_active else R.string.pod_rule_hint)
        statusText.setTextColor(Color.rgb(20, 28, 38))
    }

    private fun stopLiveDetection() {
        liveDetectionEnabled = false
        liveButton.setText(R.string.start_live)
    }

    private fun capturePod() {
        val capture = imageCapture ?: return
        val photoFile = File.createTempFile("pod-", ".jpg", cacheDir)
        val outputOptions = ImageCapture.OutputFileOptions.Builder(photoFile).build()

        statusText.setText(R.string.checking_pod)
        setControlsEnabled(false)

        capture.takePicture(
            outputOptions,
            cameraExecutor,
            object : ImageCapture.OnImageSavedCallback {
                override fun onError(exception: ImageCaptureException) {
                    runOnUiThread {
                        statusText.text = getString(R.string.capture_failed, exception.message)
                        setControlsEnabled(true)
                    }
                }

                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    val bitmap = BitmapFactory.decodeFile(photoFile.absolutePath)
                    val rotated = bitmap?.let {
                        rotateBitmap(it, exifRotationDegrees(photoFile.absolutePath))
                    }
                    if (rotated != null) processBitmap(rotated)
                }
            }
        )
    }

    private fun detectGalleryImage(uri: Uri) {
        statusText.setText(R.string.checking_pod)
        setControlsEnabled(false)

        cameraExecutor.execute {
            val rotation = contentResolver.openInputStream(uri)?.use { exifRotationDegrees(it) } ?: 0
            val bitmap = contentResolver.openInputStream(uri)?.use { input ->
                BitmapFactory.decodeStream(input)
            }
            val rotated = bitmap?.let { rotateBitmap(it, rotation) }

            if (rotated == null) {
                runOnUiThread {
                    statusText.setText(R.string.gallery_decode_failed)
                    statusText.setTextColor(Color.rgb(185, 28, 28))
                    setControlsEnabled(true)
                }
                return@execute
            }

            processBitmap(rotated)
        }
    }

    private fun processBitmap(bitmap: Bitmap) {
        val result = detector?.detect(bitmap)
        val annotated = result?.let { drawDetections(bitmap, it) } ?: bitmap
        val message = result?.message ?: getString(R.string.detector_unavailable)
        val valid = result?.isValid == true
        recordCapture("photo", valid, message, annotated)
        hasValidCapture = valid

        runOnUiThread {
            showResult(annotated, message, valid)
        }
    }

    private fun processGalleryVideo(uri: Uri) {
        statusText.setText(R.string.checking_pod)
        setControlsEnabled(false)
        startVideoButton.isEnabled = false

        cameraExecutor.execute {
            val (annotated, message, valid) = scanVideoForPOD(uri)
            if (annotated != null && valid) {
                recordCapture("video", true, message, annotated)
                hasValidCapture = true
            }
            val resultBitmap = annotated
            val resultMessage = message
            val resultValid = valid
            runOnUiThread {
                if (resultBitmap != null) {
                    showDetail(getString(R.string.video_result_title), resultBitmap, resultMessage, resultValid)
                } else {
                    statusText.text = resultMessage
                    statusText.setTextColor(Color.rgb(185, 28, 28))
                }
                setControlsEnabled(true)
                startVideoButton.isEnabled = true
            }
        }
    }

    private fun scanVideoForPOD(uri: Uri): Triple<Bitmap?, String, Boolean> {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(this, uri)
            val rotation = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            val stepMs = 500L
            val maxFrames = 300

            var bestResult: PodResult? = null
            var bestFrame: Bitmap? = null
            var bestScore = -1f
            var lastAnnotated: Bitmap? = null
            var lastMessage: String? = null
            var framesChecked = 0

            var t = 0L
            while (t <= durationMs && framesChecked < maxFrames) {
                t += stepMs
                var frame = retriever.getFrameAtTime(t * 1000, MediaMetadataRetriever.OPTION_CLOSEST_SYNC) ?: continue
                if (rotation != 0) frame = rotateBitmap(frame, rotation)
                framesChecked++

                val result = detector?.detect(frame)
                if (result == null) continue
                lastMessage = result.message
                lastAnnotated = drawDetections(frame, result)

                if (result.isValid) {
                    val score = minOf(result.personConfidence ?: 0f, result.packageConfidence ?: 0f)
                    if (score > bestScore) {
                        bestScore = score
                        bestResult = result
                        bestFrame = frame
                    }
                }
            }

            val annotated = if (bestFrame != null && bestResult != null) {
                drawDetections(bestFrame, bestResult)
            } else {
                lastAnnotated
            }

            val message = when {
                bestResult != null -> getString(R.string.video_valid_found, (bestScore * 100).toInt(), framesChecked)
                lastMessage != null -> lastMessage
                else -> getString(R.string.video_failed)
            }
            Triple(annotated, message, bestResult != null)
        } catch (e: Exception) {
            Triple(null, getString(R.string.video_failed) + ": ${e.message}", false)
        } finally {
            runCatching { retriever.release() }
        }
    }

    private fun drawDetections(bitmap: Bitmap, result: PodResult): Bitmap {
        val output = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(output)
        val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 5f
        }
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 34f
            style = Paint.Style.FILL
        }
        val labelBackground = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }

        for (detection in result.detections) {
            val color = if (detection.label == "person") Color.rgb(22, 163, 74) else Color.rgb(37, 99, 235)
            boxPaint.color = color
            labelBackground.color = color
            canvas.drawRect(detection.box, boxPaint)

            val label = "${detection.label} ${(detection.confidence * 100).toInt()}%"
            val textWidth = textPaint.measureText(label)
            val top = (detection.box.top - 46f).coerceAtLeast(0f)
            canvas.drawRect(detection.box.left, top, detection.box.left + textWidth + 24f, top + 44f, labelBackground)
            canvas.drawText(label, detection.box.left + 12f, top + 33f, textPaint)
        }

        return output
    }

    private fun rotateBitmap(bitmap: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bitmap
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun exifRotationDegrees(path: String): Int =
        exifRotationDegrees(FileInputStream(path))

    private fun exifRotationDegrees(input: InputStream): Int {
        val orientation = try {
            ExifInterface(input).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } catch (_: IOException) {
            ExifInterface.ORIENTATION_NORMAL
        }
        return when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90, ExifInterface.ORIENTATION_TRANSPOSE -> 90
            ExifInterface.ORIENTATION_ROTATE_180, ExifInterface.ORIENTATION_FLIP_VERTICAL -> 180
            ExifInterface.ORIENTATION_ROTATE_270, ExifInterface.ORIENTATION_TRANSVERSE -> 270
            else -> 0
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        detector?.close()
        cameraExecutor.shutdown()
        analysisExecutor.shutdown()
    }
}