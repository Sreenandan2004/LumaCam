package com.lumacam.lumacam

import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Range
import android.util.Rational
import android.view.Surface
import io.flutter.plugin.common.MethodChannel
import io.flutter.view.TextureRegistry
import java.io.ByteArrayOutputStream
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Camera2RawController
 * Production Android Camera2 engine for Google Pixel 7:
 * 1. Streams zero-copy live preview at 30-60 FPS directly into Flutter TextureRegistry.
 * 2. Employs hardware Auto-Exposure (AE) with EV bias, or manual ISO/shutter in PRO mode.
 * 3. Supports SCALER_CROP_REGION zoom (1x/2x+), tap-to-focus/AE metering, and Lucky Imaging burst.
 * 4. Reports only real measured telemetry (latency, frame count, mean luma, sharpness, ISO, shutter)
 *    with null for reference-based metrics (PSNR/SSIM) when no ground truth exists.
 */
class Camera2RawController(
    private val activity: Activity,
    private val context: Context,
    private val textureRegistry: TextureRegistry
) {
    companion object {
        private const val TAG = "Camera2RawController"
        private const val NIGHT_SIGHT_BURST_FRAMES = 6
        private const val MIN_ISO_FALLBACK = 50
        private const val MAX_ISO_FALLBACK = 3200
        private const val MIN_EXP_NS_FALLBACK = 1_000_000L // 1/1000s
        private const val MAX_EXP_NS_FALLBACK = 250_000_000L // 1/4s
    }

    private val cameraManager: CameraManager =
        context.getSystemService(Context.CAMERA_SERVICE) as CameraManager

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var surfaceTextureEntry: TextureRegistry.SurfaceTextureEntry? = null
    private var previewSurface: Surface? = null
    private var imageReader: ImageReader? = null
    private var rawImageReader: ImageReader? = null
    private var previewRequestBuilder: CaptureRequest.Builder? = null

    private var backgroundThread: HandlerThread? = null
    private var backgroundHandler: Handler? = null

    private var currentAlpha: Double = 100.0
    private var currentZoomRatio: Float = 1.0f
    private var maxDigitalZoom: Float = 2.0f
    private var activeArraySize: Rect? = null
    private var maxAfRegions: Int = 0
    private var maxAeRegions: Int = 0

    // Manual exposure state (PRO mode)
    private var isManualExposure: Boolean = false
    private var manualIso: Int = 400
    private var manualExposureTimeNs: Long = 16_666_667L // 1/60s
    private var isoRange: Range<Int>? = null
    private var exposureTimeRangeNs: Range<Long>? = null

    private var isRawSupported: Boolean = false
    private var rawCaptureWidth: Int? = null
    private var rawCaptureHeight: Int? = null
    private var rawWhiteLevel: Float? = null
    private var rawBlackLevels: FloatArray? = null
    private var bayerPattern: RawBayerPacker.BayerPattern? = null
    private val onnxEngine = LumaCamOnnxEngine(context)
    private var selectedCameraId: String = "0"
    private var previewWidth: Int = 1280
    private var previewHeight: Int = 720
    private var captureWidth: Int = 1280
    private var captureHeight: Int = 720
    private var sensorOrientation: Int = 90

    // Auto-Exposure hardware compensation parameters
    private var aeCompensationRange: Range<Int>? = null
    private var aeCompensationStep: Rational? = null

    // Live hardware telemetry
    private var frameCount: Long = 0
    private var lastFpsTimestamp: Long = 0
    @Volatile private var currentFps: Double = 0.0
    @Volatile private var lastObservedIso: Int? = null
    @Volatile private var lastObservedExposureTimeNs: Long? = null
    @Volatile private var lastEstimatedLuma: Double = 50.0
    @Volatile private var lastCaptureLatencyMs: Double? = null

    // Night Sight Multi-Frame Burst Accumulator & Lucky Imaging
    private var isCapturingNightSight = AtomicBoolean(false)
    private var pendingCaptureResult: MethodChannel.Result? = null
    private var pendingCaptureAlpha: Double = 100.0
    private var pendingCaptureQuarterTurns: Int = 0
    private var pendingCaptureMode: String = "NIGHT SIGHT"
    private var pendingApplyIsp: Boolean = true
    private var targetBurstFrames: Int = NIGHT_SIGHT_BURST_FRAMES
    private var captureStartTime: Long = 0

    private var burstFramesReceived: Int = 0
    private var accumulatedLuma: LongArray? = null
    private var accumulatedU: LongArray? = null
    private var accumulatedV: LongArray? = null
    private var initialBeforeBytes: ByteArray? = null

    // Sharpest Anchor Keyframe (Lucky Imaging)
    private var bestSharpnessScore: Long = -1L
    private var bestAnchorY: IntArray? = null
    private var bestAnchorU: IntArray? = null
    private var bestAnchorV: IntArray? = null

    private val previewCaptureCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            captureResult: TotalCaptureResult
        ) {
            frameCount++
            val now = System.currentTimeMillis()
            if (lastFpsTimestamp == 0L) {
                lastFpsTimestamp = now
            } else if (now - lastFpsTimestamp >= 1000) {
                currentFps = (frameCount * 1000.0) / (now - lastFpsTimestamp)
                frameCount = 0
                lastFpsTimestamp = now
            }
            captureResult.get(CaptureResult.SENSOR_SENSITIVITY)?.let { lastObservedIso = it }
            captureResult.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { lastObservedExposureTimeNs = it }
        }
    }

    private fun startBackgroundThread() {
        if (backgroundThread == null) {
            backgroundThread = HandlerThread("LumaCamCameraBackground").apply { start() }
            backgroundHandler = Handler(backgroundThread!!.looper)
        }
    }

    private fun stopBackgroundThread() {
        backgroundThread?.quitSafely()
        try {
            backgroundThread?.join()
            backgroundThread = null
            backgroundHandler = null
        } catch (e: InterruptedException) {
            Log.e(TAG, "Error stopping background thread", e)
        }
    }

    /**
     * Initializes Camera2 and returns session parameters and hardware capabilities to Flutter.
     */
    @SuppressLint("MissingPermission")
    fun initialize(result: MethodChannel.Result) {
        startBackgroundThread()
        // Load ONNX Runtime generator off the main thread when a staged/bundled model exists.
        // CPU first: NNAPI output has not been checked against the benchmarked CPU results
        backgroundHandler?.post { onnxEngine.load(preferNnapi = false) }

        try {
            for (id in cameraManager.cameraIdList) {
                val characteristics = cameraManager.getCameraCharacteristics(id)
                val facing = characteristics.get(CameraCharacteristics.LENS_FACING)
                if (facing == CameraCharacteristics.LENS_FACING_BACK) {
                    selectedCameraId = id
                    sensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
                    activeArraySize = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
                    maxDigitalZoom = (characteristics.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM) ?: 2.0f)
                        .coerceAtLeast(1.0f)
                    maxAfRegions = characteristics.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0
                    maxAeRegions = characteristics.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE) ?: 0
                    isoRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
                    exposureTimeRangeNs = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)

                    // Clamp initial manual exposure defaults to sensor capabilities
                    isoRange?.let { manualIso = manualIso.coerceIn(it.lower, it.upper) }
                    exposureTimeRangeNs?.let { manualExposureTimeNs = manualExposureTimeNs.coerceIn(it.lower, it.upper) }

                    // Probe RAW_SENSOR capability and sensor calibration constants (never hardcode Sony values)
                    val capabilities = characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
                    isRawSupported = capabilities?.any {
                        it == CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW
                    } ?: false

                    characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.let {
                        rawWhiteLevel = it.toFloat()
                    }
                    characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { blp ->
                        rawBlackLevels = floatArrayOf(
                            blp.getOffsetForIndex(0, 0).toFloat(),
                            blp.getOffsetForIndex(1, 0).toFloat(),
                            blp.getOffsetForIndex(0, 1).toFloat(),
                            blp.getOffsetForIndex(1, 1).toFloat()
                        )
                    }
                    characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)?.let { cfa ->
                        try {
                            bayerPattern = RawBayerPacker.BayerPattern.fromCamera2Arrangement(cfa)
                        } catch (e: IllegalArgumentException) {
                            Log.w(TAG, e.message ?: "Unsupported Bayer CFA")
                            bayerPattern = null
                        }
                    }

                    aeCompensationRange = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)
                    aeCompensationStep = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)

                    val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                    if (map != null) {
                        val rawSizes = map.getOutputSizes(ImageFormat.RAW_SENSOR)
                        if (rawSizes != null && rawSizes.isNotEmpty()) {
                            val chosenRaw = rawSizes.maxByOrNull { it.width.toLong() * it.height.toLong() }
                            rawCaptureWidth = chosenRaw?.width
                            rawCaptureHeight = chosenRaw?.height
                        }
                        val surfaceSizes = map.getOutputSizes(SurfaceTexture::class.java)
                        val chosenPreview = surfaceSizes.firstOrNull { it.width == 1920 && it.height == 1080 }
                            ?: surfaceSizes.firstOrNull { it.width == 1280 && it.height == 720 }
                            ?: surfaceSizes[0]
                        previewWidth = chosenPreview.width
                        previewHeight = chosenPreview.height

                        val yuvSizes = map.getOutputSizes(ImageFormat.YUV_420_888)
                        val chosenCapture = yuvSizes.firstOrNull { it.width == 1920 && it.height == 1080 }
                            ?: yuvSizes.firstOrNull { it.width == 1280 && it.height == 720 }
                            ?: yuvSizes[0]
                        captureWidth = chosenCapture.width
                        captureHeight = chosenCapture.height
                    }
                    break
                }
            }

            surfaceTextureEntry = textureRegistry.createSurfaceTexture()
            val surfaceTexture = surfaceTextureEntry!!.surfaceTexture()
            surfaceTexture.setDefaultBufferSize(previewWidth, previewHeight)
            previewSurface = Surface(surfaceTexture)

            imageReader = ImageReader.newInstance(captureWidth, captureHeight, ImageFormat.YUV_420_888, 4)
            imageReader?.setOnImageAvailableListener({ reader ->
                val image = reader.acquireLatestImage()
                if (image != null) {
                    try {
                        if (isCapturingNightSight.get()) {
                            handleNightSightBurstFrame(image)
                        }
                    } finally {
                        image.close()
                    }
                }
            }, backgroundHandler)

            if (isRawSupported && bayerPattern != null && rawWhiteLevel != null && rawBlackLevels != null) {
                rawImageReader = rawCaptureWidth?.let { w ->
                    ImageReader.newInstance(w, rawCaptureHeight!!, ImageFormat.RAW_SENSOR, 2)
                }
            }

            cameraManager.openCamera(selectedCameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    cameraDevice = camera
                    startPreviewSession(result)
                }

                override fun onDisconnected(camera: CameraDevice) {
                    camera.close()
                    cameraDevice = null
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    camera.close()
                    cameraDevice = null
                    activity.runOnUiThread {
                        result.error("CAMERA_ERROR", "Camera error code: $error", null)
                    }
                }
            }, backgroundHandler)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize Camera2", e)
            result.error("INIT_FAILED", e.message, null)
        }
    }

    private fun startPreviewSession(result: MethodChannel.Result) {
        try {
            val surfaces = listOfNotNull(previewSurface!!, imageReader!!.surface, rawImageReader?.surface)
            cameraDevice?.createCaptureSession(surfaces, object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    captureSession = session

                    previewRequestBuilder =
                        cameraDevice!!.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                            addTarget(previewSurface!!)
                            applyLiveExposureSettings(this, currentAlpha)
                            applyZoomCrop(this, currentZoomRatio)
                        }

                    session.setRepeatingRequest(
                        previewRequestBuilder!!.build(),
                        previewCaptureCallback,
                        backgroundHandler
                    )

                    val minIso = isoRange?.lower ?: MIN_ISO_FALLBACK
                    val maxIso = isoRange?.upper ?: MAX_ISO_FALLBACK
                    val minExp = exposureTimeRangeNs?.lower ?: MIN_EXP_NS_FALLBACK
                    val maxExp = exposureTimeRangeNs?.upper ?: MAX_EXP_NS_FALLBACK

                    activity.runOnUiThread {
                        val response = mapOf(
                            "textureId" to surfaceTextureEntry!!.id(),
                            "previewWidth" to previewWidth,
                            "previewHeight" to previewHeight,
                            "isRawSupported" to isRawSupported,
                            "sensorName" to if (isRawSupported) "Camera2 Level 3 (RAW_SENSOR)" else "Camera2 Standard",
                            "fps" to currentFps,
                            "sensorOrientation" to sensorOrientation,
                            "maxDigitalZoom" to maxDigitalZoom.toDouble(),
                            "minIso" to minIso,
                            "maxIso" to maxIso,
                            "minExposureTimeNs" to minExp,
                            "maxExposureTimeNs" to maxExp,
                            "bayerPattern" to bayerPattern?.name,
                            "rawWhiteLevel" to rawWhiteLevel?.toDouble(),
                            "rawCaptureWidth" to rawCaptureWidth,
                            "rawCaptureHeight" to rawCaptureHeight,
                            "onnxLoaded" to onnxEngine.isLoaded,
                            "onnxProvider" to onnxEngine.activeProvider
                        )
                        result.success(response)
                    }
                }

                override fun onConfigureFailed(session: CameraCaptureSession) {
                    activity.runOnUiThread {
                        result.error("CONFIG_FAILED", "Camera capture session configuration failed", null)
                    }
                }
            }, backgroundHandler)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to start preview session", e)
            activity.runOnUiThread {
                result.error("SESSION_FAILED", e.message, null)
            }
        }
    }

    /**
     * Computes a centered SCALER_CROP_REGION rectangle for the requested zoom ratio.
     */
    private fun computeCropRegion(zoomRatio: Float): Rect? {
        val active = activeArraySize ?: return null
        val clampedZoom = zoomRatio.coerceIn(1.0f, maxDigitalZoom)
        val cropW = (active.width() / clampedZoom).toInt().coerceAtLeast(1)
        val cropH = (active.height() / clampedZoom).toInt().coerceAtLeast(1)
        val left = active.left + (active.width() - cropW) / 2
        val top = active.top + (active.height() - cropH) / 2
        return Rect(left, top, left + cropW, top + cropH)
    }

    private fun applyZoomCrop(builder: CaptureRequest.Builder, zoomRatio: Float) {
        val crop = computeCropRegion(zoomRatio) ?: return
        builder.set(CaptureRequest.SCALER_CROP_REGION, crop)
    }

    /**
     * Applies hardware AE (with EV bias) or manual ISO/shutter exposure when PRO manual mode is active.
     */
    private fun applyLiveExposureSettings(builder: CaptureRequest.Builder, alpha: Double) {
        try {
            builder.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
            builder.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)

            if (isManualExposure) {
                val safeIso = isoRange?.let { manualIso.coerceIn(it.lower, it.upper) } ?: manualIso
                val safeExp = exposureTimeRangeNs?.let { manualExposureTimeNs.coerceIn(it.lower, it.upper) }
                    ?: manualExposureTimeNs
                builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                builder.set(CaptureRequest.SENSOR_SENSITIVITY, safeIso)
                builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, safeExp)
                return
            }

            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            val compRange = aeCompensationRange
            if (compRange != null && (compRange.lower != 0 || compRange.upper != 0)) {
                val normalized = ((alpha - 100.0) / 100.0).coerceIn(-1.0, 2.0)
                val targetStep = if (normalized >= 0) {
                    (normalized * compRange.upper).toInt().coerceIn(0, compRange.upper)
                } else {
                    ((-normalized) * compRange.lower).toInt().coerceIn(compRange.lower, 0)
                }
                builder.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, targetStep)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Could not apply exposure settings", e)
        }
    }

    private fun pushRepeatingPreview() {
        val builder = previewRequestBuilder ?: return
        val session = captureSession ?: return
        applyLiveExposureSettings(builder, currentAlpha)
        applyZoomCrop(builder, currentZoomRatio)
        session.setRepeatingRequest(builder.build(), previewCaptureCallback, backgroundHandler)
    }

    fun setExposureAlpha(alpha: Double, result: MethodChannel.Result) {
        this.currentAlpha = alpha
        try {
            pushRepeatingPreview()
            result.success(true)
        } catch (e: Exception) {
            Log.w(TAG, "Failed to update exposure live", e)
            result.error("EXPOSURE_FAILED", e.message, null)
        }
    }

    /**
     * Updates digital zoom via SCALER_CROP_REGION on both live preview and subsequent captures.
     */
    fun setZoom(zoomRatio: Double, result: MethodChannel.Result) {
        currentZoomRatio = zoomRatio.toFloat().coerceIn(1.0f, maxDigitalZoom)
        try {
            pushRepeatingPreview()
            result.success(currentZoomRatio.toDouble())
        } catch (e: Exception) {
            Log.w(TAG, "Failed to update zoom", e)
            result.error("ZOOM_FAILED", e.message, null)
        }
    }

    /**
     * Sets manual ISO and shutter speed (PRO mode) or returns to hardware Auto-Exposure.
     */
    fun setManualExposure(
        manual: Boolean,
        iso: Int?,
        exposureTimeNs: Long?,
        result: MethodChannel.Result
    ) {
        isManualExposure = manual
        if (iso != null) {
            manualIso = isoRange?.let { iso.coerceIn(it.lower, it.upper) } ?: iso
        }
        if (exposureTimeNs != null) {
            manualExposureTimeNs = exposureTimeRangeNs?.let {
                exposureTimeNs.coerceIn(it.lower, it.upper)
            } ?: exposureTimeNs
        }
        try {
            pushRepeatingPreview()
            result.success(
                mapOf(
                    "manual" to isManualExposure,
                    "iso" to manualIso,
                    "exposureTimeNs" to manualExposureTimeNs
                )
            )
        } catch (e: Exception) {
            Log.w(TAG, "Failed to update manual exposure", e)
            result.error("MANUAL_EXPOSURE_FAILED", e.message, null)
        }
    }

    /**
     * Triggers tap-to-focus and AE metering around a normalized viewfinder coordinate (0..1, 0..1).
     */
    fun setFocusPoint(normX: Double, normY: Double, quarterTurns: Int, result: MethodChannel.Result) {
        val builder = previewRequestBuilder
        val session = captureSession
        val crop = computeCropRegion(currentZoomRatio) ?: activeArraySize
        if (builder == null || session == null || crop == null) {
            result.success(false)
            return
        }

        try {
            val u = normX.coerceIn(0.0, 1.0)
            val v = normY.coerceIn(0.0, 1.0)
            // Transform UI coordinates into sensor coordinate space based on orientation
            val rot = (sensorOrientation + quarterTurns * 90) % 360
            val (sx, sy) = when (rot) {
                90 -> Pair(v, 1.0 - u)
                180 -> Pair(1.0 - u, 1.0 - v)
                270 -> Pair(1.0 - v, u)
                else -> Pair(u, v)
            }

            val boxW = max(1, (crop.width() * 0.14).toInt())
            val boxH = max(1, (crop.height() * 0.14).toInt())
            val centerX = (crop.left + sx * crop.width()).toInt()
            val centerY = (crop.top + sy * crop.height()).toInt()
            val left = (centerX - boxW / 2).coerceIn(crop.left, crop.right - boxW)
            val top = (centerY - boxH / 2).coerceIn(crop.top, crop.bottom - boxH)
            val meteringRect = MeteringRectangle(
                left, top, boxW, boxH, MeteringRectangle.METERING_WEIGHT_MAX - 1
            )
            val regions = arrayOf(meteringRect)

            if (maxAfRegions > 0) builder.set(CaptureRequest.CONTROL_AF_REGIONS, regions)
            if (maxAeRegions > 0 && !isManualExposure) builder.set(CaptureRequest.CONTROL_AE_REGIONS, regions)

            // Trigger one-shot AF scan at tapped point
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
            builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadataCompat.AF_TRIGGER_START)
            session.capture(builder.build(), previewCaptureCallback, backgroundHandler)

            // Resume repeating request with updated metering regions and idle AF trigger
            builder.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadataCompat.AF_TRIGGER_IDLE)
            session.setRepeatingRequest(builder.build(), previewCaptureCallback, backgroundHandler)

            // Return to continuous AF after 3 seconds so viewfinder stays responsive
            backgroundHandler?.postDelayed({
                try {
                    previewRequestBuilder?.let { b ->
                        b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                        b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadataCompat.AF_TRIGGER_IDLE)
                        captureSession?.setRepeatingRequest(b.build(), previewCaptureCallback, backgroundHandler)
                    }
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to restore continuous AF", e)
                }
            }, 3000L)

            result.success(true)
        } catch (e: Exception) {
            Log.w(TAG, "Failed to set focus point", e)
            result.error("FOCUS_FAILED", e.message, null)
        }
    }

    /**
     * Returns real measured live hardware telemetry (no fabricated PSNR/SSIM values).
     */
    fun getTelemetry(result: MethodChannel.Result) {
        result.success(
            mapOf(
                "fps" to currentFps,
                "iso" to lastObservedIso,
                "exposureTimeNs" to lastObservedExposureTimeNs,
                "meanLuma" to lastEstimatedLuma,
                "zoomRatio" to currentZoomRatio.toDouble(),
                "lastCaptureLatencyMs" to lastCaptureLatencyMs,
                "isManualExposure" to isManualExposure,
                "isRawSupported" to isRawSupported,
                "bayerPattern" to bayerPattern?.name,
                "rawWhiteLevel" to rawWhiteLevel?.toDouble(),
                "onnxLoaded" to onnxEngine.isLoaded,
                "onnxProvider" to onnxEngine.activeProvider
            )
        )
    }

    /**
     * Reports on-device ONNX Runtime model load status and RAW_SENSOR calibration metadata.
     */
    fun getOnnxStatus(result: MethodChannel.Result) {
        val status = onnxEngine.getStatusMap().toMutableMap()
        status["isRawSupported"] = isRawSupported
        status["bayerPattern"] = bayerPattern?.name
        status["rawWhiteLevel"] = rawWhiteLevel?.toDouble()
        status["rawBlackLevels"] = rawBlackLevels?.map { it.toDouble() }
        status["rawCaptureWidth"] = rawCaptureWidth
        status["rawCaptureHeight"] = rawCaptureHeight
        result.success(status)
    }

    /**
     * Attempts to load/reload the staged ONNX generator off the UI thread.
     */
    fun loadOnnxModel(preferNnapi: Boolean, result: MethodChannel.Result) {
        startBackgroundThread()
        backgroundHandler?.post {
            onnxEngine.load(preferNnapi = preferNnapi)
            val status = onnxEngine.getStatusMap()
            activity.runOnUiThread { result.success(status) }
        }
    }

    /**
     * Starts adaptive burst capture:
     * - BURST mode: Rapid 3-frame freeze capture.
     * - NIGHT SIGHT mode: Adaptive 3-to-6 frame integration based on real-time scene lux.
     * - PRO mode: 4-frame capture honoring manual ISO/shutter settings.
     */
    fun captureImage(
        alpha: Double,
        quarterTurns: Int,
        mode: String,
        applyIsp: Boolean,
        result: MethodChannel.Result
    ) {
        val captureAlpha = if (alpha > 0) alpha else currentAlpha

        if (cameraDevice == null || captureSession == null || imageReader == null) {
            deliverFallbackCapture(captureAlpha, result, "Camera session unavailable")
            return
        }

        if (!isCapturingNightSight.compareAndSet(false, true)) {
            deliverFallbackCapture(captureAlpha, result, "Capture already in progress")
            return
        }

        if (!mode.contains("BURST") && rawImageReader != null && onnxEngine.isLoaded) {
            captureWithModel(captureAlpha, quarterTurns, applyIsp, result)
            return
        }

        pendingCaptureResult = result
        pendingCaptureAlpha = captureAlpha
        pendingCaptureQuarterTurns = quarterTurns
        pendingCaptureMode = mode
        pendingApplyIsp = applyIsp
        captureStartTime = System.currentTimeMillis()

        burstFramesReceived = 0
        bestSharpnessScore = -1L
        bestAnchorY = null
        bestAnchorU = null
        bestAnchorV = null
        accumulatedLuma = null
        accumulatedU = null
        accumulatedV = null
        initialBeforeBytes = null

        targetBurstFrames = when {
            mode.contains("BURST") -> 3
            mode.contains("PRO") -> 4
            else -> if (lastEstimatedLuma > 45.0) 3 else NIGHT_SIGHT_BURST_FRAMES
        }

        try {
            val burstRequests = ArrayList<CaptureRequest>()
            for (i in 0 until targetBurstFrames) {
                val requestBuilder = cameraDevice!!.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    addTarget(imageReader!!.surface)
                    applyLiveExposureSettings(this, captureAlpha)
                    applyZoomCrop(this, currentZoomRatio)
                }
                burstRequests.add(requestBuilder.build())
            }

            captureSession?.captureBurst(burstRequests, null, backgroundHandler)

            val watchdogTimeout = if (mode.contains("BURST")) 1200L else 3500L
            backgroundHandler?.postDelayed({
                if (isCapturingNightSight.get()) {
                    finalizeNightSightCapture()
                }
            }, watchdogTimeout)
        } catch (e: Exception) {
            Log.e(TAG, "Error triggering burst capture", e)
            isCapturingNightSight.set(false)
            pendingCaptureResult = null
            deliverFallbackCapture(captureAlpha, result, e.message)
        }
    }

    /**
     * Takes one RAW frame and runs the generator on it. Any failure is reported to Flutter;
     * it never silently returns a photo the model did not produce.
     */
    private fun captureWithModel(alpha: Double, quarterTurns: Int, applyIsp: Boolean, result: MethodChannel.Result) {
        val reader = rawImageReader!!
        val started = System.currentTimeMillis()
        val rotation = (sensorOrientation + quarterTurns * 90) % 360
        val zoom = currentZoomRatio
        val delivered = AtomicBoolean(false)

        fun fail(reason: String?) {
            if (!delivered.compareAndSet(false, true)) return
            Log.e(TAG, "Model capture failed: $reason")
            isCapturingNightSight.set(false)
            deliverFallbackCapture(alpha, result, reason ?: "Model capture failed")
        }

        reader.setOnImageAvailableListener({ source ->
            try {
                val frame = source.acquireLatestImage()?.use { image ->
                    val plane = image.planes[0]
                    RawBayerPacker.packFrame(
                        rawBuffer = plane.buffer,
                        rowStride = plane.rowStride,
                        srcWidth = image.width,
                        srcHeight = image.height,
                        blackLevels = rawBlackLevels!!,
                        whiteLevel = rawWhiteLevel!!,
                        pattern = bayerPattern!!,
                        // shortcut: half resolution (~3 MP) keeps it to ~20 tiles; use 1 if the phone is fast enough
                        bin = if (zoom >= 2f) 1 else 2,
                        zoom = zoom
                    )
                }
                // The timeout may already have answered Flutter
                if (frame != null && delivered.compareAndSet(false, true)) {
                    // Own thread: inference takes seconds and must not block camera callbacks
                    Thread { deliverModelPhoto(frame, alpha, rotation, zoom, applyIsp, started, result) }.start()
                }
            } catch (e: Exception) {
                fail(e.message)
            }
        }, backgroundHandler)

        try {
            val request = cameraDevice!!.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                addTarget(reader.surface)
                applyLiveExposureSettings(this, alpha)
            }.build()
            captureSession!!.capture(request, null, backgroundHandler)
            backgroundHandler?.postDelayed({ fail("Timed out waiting for the RAW frame") }, 4000L)
        } catch (e: Exception) {
            fail(e.message)
        }
    }

    private fun deliverModelPhoto(
        frame: PackedBayer,
        alpha: Double,
        rotation: Int,
        zoom: Float,
        applyIsp: Boolean,
        started: Long,
        result: MethodChannel.Result
    ) {
        try {
            // The slider's 100x position is 0 EV
            val ev = (ln(alpha / 100.0) / ln(2.0)).toFloat()
            val gain = RawPhotoEnhancer.meterGain(frame, ev)
            var modelMs = 0.0
            val rgb = RawPhotoEnhancer.enhance(frame, gain) { tile, conditioning ->
                onnxEngine.enhanceRaw(tile, conditioning).also { modelMs += it.latencyMs }.rgbNchw
            }
            val after = RawPhotoEnhancer.toArgb(
                rgb, 2 * frame.width, 2 * frame.height, inputIsLinear = false,
                awbStrength = if (applyIsp) 0.5f else 0f, saturation = if (applyIsp) 1.15f else 1f
            )
            val before = RawPhotoEnhancer.toArgb(
                RawPhotoEnhancer.gainOnly(frame, gain), frame.width, frame.height, inputIsLinear = true,
                awbStrength = 1f, saturation = 1f
            )
            val afterBytes = encodeUprightJpeg(after, rotation)
            val beforeBytes = encodeUprightJpeg(before, rotation)
            val latencyMs = (System.currentTimeMillis() - started).toDouble()
            lastCaptureLatencyMs = latencyMs
            Log.i(TAG, "Model photo: gain=$gain, model=${modelMs}ms on ${onnxEngine.activeProvider}, total=${latencyMs}ms")
            val sideways = rotation % 180 != 0
            activity.runOnUiThread {
                result.success(
                    mapOf(
                        "imageBytes" to afterBytes,
                        "beforeBytes" to beforeBytes,
                        "width" to if (sideways) after.height else after.width,
                        "height" to if (sideways) after.width else after.height,
                        "alpha" to gain.toDouble(),
                        "latencyMs" to latencyMs,
                        "modelLatencyMs" to modelMs,
                        "pipeline" to "MODEL",
                        "framesIntegrated" to 1,
                        "meanLuma" to lastEstimatedLuma,
                        "zoomRatio" to zoom.toDouble(),
                        "iso" to lastObservedIso,
                        "exposureTimeNs" to lastObservedExposureTimeNs,
                        "isRaw" to true,
                        "sensorOrientation" to sensorOrientation,
                        "ispApplied" to applyIsp
                    )
                )
            }
        } catch (e: Throwable) { // Throwable: a full-frame photo can run out of memory
            Log.e(TAG, "Model photo failed", e)
            deliverFallbackCapture(alpha, result, "Model photo failed: ${e.message}")
        } finally {
            isCapturingNightSight.set(false)
        }
    }

    private fun encodeUprightJpeg(image: ArgbImage, rotation: Int): ByteArray {
        val bitmap = Bitmap.createBitmap(image.pixels, image.width, image.height, Bitmap.Config.ARGB_8888)
        val upright = rotateBitmap(bitmap, rotation)
        val stream = ByteArrayOutputStream()
        upright.compress(Bitmap.CompressFormat.JPEG, 95, stream)
        if (upright !== bitmap) upright.recycle()
        bitmap.recycle()
        return stream.toByteArray()
    }

    private fun handleNightSightBurstFrame(image: Image) {
        val width = image.width
        val height = image.height

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuffer = yPlane.buffer
        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer

        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        val uRowStride = uPlane.rowStride
        val uPixelStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixelStride = vPlane.pixelStride

        val uvW = width / 2
        val uvH = height / 2

        if (accumulatedLuma == null) {
            accumulatedLuma = LongArray(width * height)
            accumulatedU = LongArray(uvW * uvH)
            accumulatedV = LongArray(uvW * uvH)
        }

        val yCurrent = IntArray(width * height)
        for (y in 0 until height) {
            val rowStart = y * yRowStride
            val outRow = y * width
            for (x in 0 until width) {
                val lum = yBuffer.get(rowStart + x * yPixelStride).toInt() and 0xFF
                yCurrent[outRow + x] = lum
                accumulatedLuma!![outRow + x] += lum.toLong()
            }
        }

        val uCurrent = IntArray(uvW * uvH)
        val vCurrent = IntArray(uvW * uvH)
        for (y in 0 until uvH) {
            val uRow = y * uRowStride
            val vRow = y * vRowStride
            val outRow = y * uvW
            for (x in 0 until uvW) {
                val u = uBuffer.get(uRow + x * uPixelStride).toInt() and 0xFF
                val v = vBuffer.get(vRow + x * vPixelStride).toInt() and 0xFF
                uCurrent[outRow + x] = u
                vCurrent[outRow + x] = v
                accumulatedU!![outRow + x] += u.toLong()
                accumulatedV!![outRow + x] += v.toLong()
            }
        }

        // Lucky Imaging: gradient energy sharpness score
        var frameSharpness = 0L
        val step = 4
        for (y in 0 until height - step step step) {
            val r0 = y * width
            val r1 = (y + step) * width
            for (x in 0 until width - step step step) {
                val center = yCurrent[r0 + x]
                val right = yCurrent[r0 + x + step]
                val down = yCurrent[r1 + x]
                frameSharpness += abs(right - center) + abs(down - center)
            }
        }

        if (frameSharpness > bestSharpnessScore || bestAnchorY == null) {
            bestSharpnessScore = frameSharpness
            bestAnchorY = yCurrent
            bestAnchorU = uCurrent
            bestAnchorV = vCurrent
        }

        if (burstFramesReceived == 0) {
            var lumaSum = 0L
            val sampleStep = 16
            for (i in 0 until width * height step sampleStep) {
                lumaSum += yCurrent[i]
            }
            lastEstimatedLuma = lumaSum.toDouble() / ((width * height + sampleStep - 1) / sampleStep)
            if (pendingCaptureMode.contains("NIGHT SIGHT") && lastEstimatedLuma > 45.0) {
                targetBurstFrames = 3
            }
        }

        burstFramesReceived++

        if (burstFramesReceived >= targetBurstFrames) {
            finalizeNightSightCapture()
        }
    }

    private fun generateBeforeBaselineJpeg(
        yData: IntArray,
        uData: IntArray,
        vData: IntArray,
        width: Int,
        height: Int,
        uvW: Int
    ): ByteArray {
        val beforePixels = IntArray(width * height)
        val linearIsoGain = (pendingCaptureAlpha / 25.0).coerceIn(1.2, 8.0)

        for (y in 0 until height) {
            val uvY = y / 2
            val yRow = y * width
            val uvRow = uvY * uvW
            for (x in 0 until width) {
                val rawY = yData[yRow + x]
                val noisyY = (rawY * linearIsoGain).toInt().coerceIn(0, 255)
                val u = uData[uvRow + (x / 2)]
                val v = vData[uvRow + (x / 2)]

                val c = noisyY - 16
                val d = u - 128
                val e = v - 128
                val r = ((298 * c + 409 * e + 128) shr 8).coerceIn(0, 255)
                val g = ((298 * c - 100 * d - 208 * e + 128) shr 8).coerceIn(0, 255)
                val b = ((298 * c + 516 * d + 128) shr 8).coerceIn(0, 255)
                beforePixels[yRow + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        val bitmap = Bitmap.createBitmap(beforePixels, width, height, Bitmap.Config.ARGB_8888)
        val uprightBitmap = rotateBitmap(bitmap, getEffectiveCaptureRotation())
        val stream = ByteArrayOutputStream()
        uprightBitmap.compress(Bitmap.CompressFormat.JPEG, 88, stream)
        val bytes = stream.toByteArray()
        if (uprightBitmap !== bitmap) uprightBitmap.recycle()
        bitmap.recycle()
        return bytes
    }

    private fun finalizeNightSightCapture() {
        if (!isCapturingNightSight.compareAndSet(true, false)) return

        val result = pendingCaptureResult ?: return
        pendingCaptureResult = null

        val alpha = pendingCaptureAlpha
        val applyIsp = pendingApplyIsp
        val frames = max(1, burstFramesReceived)
        val width = captureWidth
        val height = captureHeight
        val uvW = width / 2
        val uvH = height / 2

        val lumaAcc = accumulatedLuma ?: LongArray(width * height)
        val uAcc = accumulatedU ?: LongArray(uvW * uvH)
        val vAcc = accumulatedV ?: LongArray(uvW * uvH)

        val yAveraged = IntArray(width * height) { (lumaAcc[it] / frames).toInt().coerceIn(0, 255) }
        val uAveraged = IntArray(uvW * uvH) { (uAcc[it] / frames).toInt().coerceIn(0, 255) }
        val vAveraged = IntArray(uvW * uvH) { (vAcc[it] / frames).toInt().coerceIn(0, 255) }

        val anchorY = bestAnchorY ?: yAveraged
        val anchorU = bestAnchorU ?: uAveraged
        val anchorV = bestAnchorV ?: vAveraged

        initialBeforeBytes = generateBeforeBaselineJpeg(anchorY, anchorU, anchorV, width, height, uvW)

        val afterPixels = IntArray(width * height)

        if (!applyIsp) {
            // Bypassed ISP: simple BT.601 decode of the sharpest anchor frame
            for (y in 0 until height) {
                val uvY = (y / 2).coerceIn(0, uvH - 1)
                val yRow = y * width
                val uvRow = uvY * uvW
                for (x in 0 until width) {
                    val uvX = (x / 2).coerceIn(0, uvW - 1)
                    val c = anchorY[yRow + x] - 16
                    val d = anchorU[uvRow + uvX] - 128
                    val e = anchorV[uvRow + uvX] - 128
                    val r = ((298 * c + 409 * e + 128) shr 8).coerceIn(0, 255)
                    val g = ((298 * c - 100 * d - 208 * e + 128) shr 8).coerceIn(0, 255)
                    val b = ((298 * c + 516 * d + 128) shr 8).coerceIn(0, 255)
                    afterPixels[yRow + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
        } else {
            val boostGain = 1.0 + (alpha / 45.0).coerceIn(0.2, 5.0)
            val toneMapLut = IntArray(256)
            for (i in 0..255) {
                val norm = (i / 255.0) * boostGain
                val mapped = 255.0 * (norm / (1.0 + 0.35 * norm))
                toneMapLut[i] = mapped.toInt().coerceIn(0, 255)
            }

            val cleanU = IntArray(uvW * uvH)
            val cleanV = IntArray(uvW * uvH)
            for (y in 1 until uvH - 1) {
                val row = y * uvW
                for (x in 1 until uvW - 1) {
                    var sumU = 0
                    var sumV = 0
                    for (dy in -1..1) {
                        val nRow = (y + dy) * uvW
                        for (dx in -1..1) {
                            sumU += uAveraged[nRow + (x + dx)]
                            sumV += vAveraged[nRow + (x + dx)]
                        }
                    }
                    cleanU[row + x] = sumU / 9
                    cleanV[row + x] = sumV / 9
                }
            }

            for (y in 0 until height) {
                val uvY = (y / 2).coerceIn(0, uvH - 1)
                val yRow = y * width
                val uvRow = uvY * uvW
                val hasNeighborsY = (y in 1 until height - 1)

                for (x in 0 until width) {
                    val anchorLum = anchorY[yRow + x]
                    val avgLum = yAveraged[yRow + x]
                    val baseLum = if (abs(anchorLum - avgLum) > 20) anchorLum else avgLum
                    val lumaMapped = toneMapLut[baseLum]

                    val localBlur: Double = if (hasNeighborsY && x in 1 until width - 1) {
                        val yUp = anchorY[(y - 1) * width + x]
                        val yDown = anchorY[(y + 1) * width + x]
                        val yLeft = anchorY[yRow + (x - 1)]
                        val yRight = anchorY[yRow + (x + 1)]
                        (yUp + yDown + yLeft + yRight) / 4.0
                    } else {
                        anchorLum.toDouble()
                    }

                    val rawHighFreq = anchorLum.toDouble() - localBlur
                    val detailBoost = if (abs(rawHighFreq) >= 3.0) rawHighFreq * 1.40 else rawHighFreq * 0.25
                    val lumaSharpened = (lumaMapped + detailBoost).toInt().coerceIn(0, 255)

                    val uvX = (x / 2).coerceIn(0, uvW - 1)
                    val uRaw = cleanU[uvRow + uvX].takeIf { it > 0 } ?: anchorU[uvRow + uvX]
                    val vRaw = cleanV[uvRow + uvX].takeIf { it > 0 } ?: anchorV[uvRow + uvX]

                    val uBoost = (128 + ((uRaw - 128) * 1.25)).toInt().coerceIn(0, 255)
                    val vBoost = (128 + ((vRaw - 128) * 1.25)).toInt().coerceIn(0, 255)

                    val c = lumaSharpened - 16
                    val d = uBoost - 128
                    val e = vBoost - 128
                    val r = ((298 * c + 409 * e + 128) shr 8).coerceIn(0, 255)
                    val g = ((298 * c - 100 * d - 208 * e + 128) shr 8).coerceIn(0, 255)
                    val b = ((298 * c + 516 * d + 128) shr 8).coerceIn(0, 255)
                    afterPixels[yRow + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
        }

        val afterBitmap = Bitmap.createBitmap(afterPixels, width, height, Bitmap.Config.ARGB_8888)
        val uprightAfter = rotateBitmap(afterBitmap, getEffectiveCaptureRotation())
        // Capture output dimensions BEFORE recycling the bitmap.
        val outWidth = uprightAfter.width
        val outHeight = uprightAfter.height
        val afterStream = ByteArrayOutputStream()
        uprightAfter.compress(Bitmap.CompressFormat.JPEG, 95, afterStream)
        val afterBytes = afterStream.toByteArray()
        if (uprightAfter !== afterBitmap) uprightAfter.recycle()
        afterBitmap.recycle()

        val latencyMs = (System.currentTimeMillis() - captureStartTime).toDouble()
        lastCaptureLatencyMs = latencyMs
        val beforeBytes = initialBeforeBytes ?: afterBytes
        val sharpness = max(0L, bestSharpnessScore)

        activity.runOnUiThread {
            val response = mapOf(
                "imageBytes" to afterBytes,
                "beforeBytes" to beforeBytes,
                "width" to outWidth,
                "height" to outHeight,
                "alpha" to alpha,
                "latencyMs" to latencyMs,
                // Reference-based metrics are unavailable on live camera captures (no ground truth).
                "psnr" to null,
                "ssim" to null,
                "pipeline" to "ISP_BURST",
                "framesIntegrated" to burstFramesReceived,
                "meanLuma" to lastEstimatedLuma,
                "sharpnessScore" to sharpness,
                "zoomRatio" to currentZoomRatio.toDouble(),
                "iso" to lastObservedIso,
                "exposureTimeNs" to lastObservedExposureTimeNs,
                "isRaw" to isRawSupported,
                "sensorOrientation" to sensorOrientation,
                "ispApplied" to applyIsp
            )
            result.success(response)
        }
    }

    private fun getEffectiveCaptureRotation(): Int {
        return (sensorOrientation + pendingCaptureQuarterTurns * 90) % 360
    }

    private fun rotateBitmap(bitmap: Bitmap, degrees: Int): Bitmap {
        if (degrees % 360 == 0) return bitmap
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun deliverFallbackCapture(alpha: Double, result: MethodChannel.Result, reason: String?) {
        activity.runOnUiThread {
            val response = mapOf(
                "imageBytes" to null,
                "beforeBytes" to null,
                "width" to previewWidth,
                "height" to previewHeight,
                "alpha" to alpha,
                "latencyMs" to null,
                "psnr" to null,
                "ssim" to null,
                "framesIntegrated" to 0,
                "meanLuma" to lastEstimatedLuma,
                "sharpnessScore" to null,
                "zoomRatio" to currentZoomRatio.toDouble(),
                "iso" to lastObservedIso,
                "exposureTimeNs" to lastObservedExposureTimeNs,
                "isRaw" to isRawSupported,
                "sensorOrientation" to sensorOrientation,
                "error" to reason
            )
            result.success(response)
        }
    }

    fun dispose(result: MethodChannel.Result) {
        try {
            captureSession?.close()
            captureSession = null

            cameraDevice?.close()
            cameraDevice = null

            previewSurface?.release()
            previewSurface = null

            imageReader?.close()
            imageReader = null

            rawImageReader?.close()
            rawImageReader = null

            surfaceTextureEntry?.release()
            surfaceTextureEntry = null

            onnxEngine.close()

            stopBackgroundThread()
            result.success(true)
        } catch (e: Exception) {
            Log.e(TAG, "Error disposing Camera2 controller", e)
            result.error("DISPOSE_FAILED", e.message, null)
        }
    }
}

private object CameraMetadataCompat {
    const val AF_TRIGGER_IDLE = 0
    const val AF_TRIGGER_START = 1
}
