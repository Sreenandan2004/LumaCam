package com.lumacam.lumacam

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.File
import java.nio.FloatBuffer

/**
 * On-device ONNX Runtime wrapper for LumaCam's Exposure-Conditioned Attention U-Net generator.
 *
 * Contract (`docs/api_specifications.md`):
 * - Inputs:
 *   - `input_bayer`: float32 `(1, 4, 256, 256)` NCHW `[R, G1, B, G2]`, clamped to `[0, 1]`
 *   - `alpha_exposure`: float32 `(1, 1)` raw exposure ratio (trained range ~100..300)
 * - Output:
 *   - `enhanced_rgb`: float32 `(1, 3, 512, 512)` NCHW gamma-encoded sRGB in `[0, 1]`
 *
 * Model lookup order (respects `.gitignore` / OD-4 so large binaries stay out of git):
 * 1. Staged file on device: `<filesDir>/models/lumacam_generator_int8.onnx`
 * 2. Bundled asset: `assets/models/lumacam_generator_int8.onnx`
 */
class LumaCamOnnxEngine(private val context: Context) {
    companion object {
        private const val TAG = "LumaCamOnnxEngine"
        const val MODEL_FILENAME = "lumacam_generator_int8.onnx"
        const val ASSET_MODEL_PATH = "models/$MODEL_FILENAME"
        const val INPUT_BAYER_NAME = "input_bayer"
        const val INPUT_ALPHA_NAME = "alpha_exposure"
        const val OUTPUT_RGB_NAME = "enhanced_rgb"
        const val PACKED_H = RawBayerPacker.MODEL_PACKED_SIZE
        const val PACKED_W = RawBayerPacker.MODEL_PACKED_SIZE
        const val OUTPUT_H = RawBayerPacker.MODEL_INPUT_RAW_SIZE
        const val OUTPUT_W = RawBayerPacker.MODEL_INPUT_RAW_SIZE
    }

    data class InferenceResult(
        val rgbNchw: FloatArray,
        val width: Int,
        val height: Int,
        val latencyMs: Double,
        val provider: String,
        val modelName: String
    )

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null

    @Volatile var isLoaded: Boolean = false
        private set
    @Volatile var activeModelPath: String? = null
        private set
    @Volatile var activeProvider: String = "NONE"
        private set
    @Volatile var lastError: String? = null
        private set

    /**
     * Resolves and loads the quantized ONNX generator. Returns true if ready for inference.
     */
    @Synchronized
    fun load(preferNnapi: Boolean = true): Boolean {
        close()
        lastError = null

        val stagedFile = resolveModelFile()
        if (stagedFile == null) {
            lastError = "Model '$MODEL_FILENAME' not found in ${File(context.filesDir, ASSET_MODEL_PATH).absolutePath} or APK assets/$ASSET_MODEL_PATH"
            Log.i(TAG, lastError!!)
            return false
        }

        val ortEnv = OrtEnvironment.getEnvironment()
        env = ortEnv

        // Attempt NNAPI first for Tensor G2 / NPU acceleration, falling back loudly to CPU.
        if (preferNnapi) {
            try {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads(4)
                    addNnapi()
                }
                session = ortEnv.createSession(stagedFile.absolutePath, opts)
                validateContract(session!!)
                activeProvider = "NNAPI"
                activeModelPath = stagedFile.absolutePath
                isLoaded = true
                Log.i(TAG, "Loaded ONNX model with NNAPI: ${stagedFile.absolutePath}")
                return true
            } catch (e: Exception) {
                Log.w(TAG, "NNAPI initialization failed, falling back to CPUExecutionProvider: ${e.message}")
                session?.close()
                session = null
            }
        }

        return try {
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(4)
            }
            session = ortEnv.createSession(stagedFile.absolutePath, opts)
            validateContract(session!!)
            activeProvider = "CPU (4T)"
            activeModelPath = stagedFile.absolutePath
            isLoaded = true
            Log.i(TAG, "Loaded ONNX model with CPU (4T): ${stagedFile.absolutePath}")
            true
        } catch (e: Exception) {
            lastError = "Failed to load ONNX session: ${e.message}"
            Log.e(TAG, lastError!!, e)
            close()
            false
        }
    }

    private fun resolveModelFile(): File? {
        val internalFile = File(context.filesDir, ASSET_MODEL_PATH)
        if (internalFile.exists() && internalFile.length() > 0L) {
            return internalFile
        }

        return try {
            context.assets.open(ASSET_MODEL_PATH).use { input ->
                internalFile.parentFile?.mkdirs()
                internalFile.outputStream().use { output -> input.copyTo(output) }
            }
            if (internalFile.exists() && internalFile.length() > 0L) internalFile else null
        } catch (_: Exception) {
            null
        }
    }

    private fun validateContract(ortSession: OrtSession) {
        val inputs = ortSession.inputNames
        val outputs = ortSession.outputNames
        require(INPUT_BAYER_NAME in inputs && INPUT_ALPHA_NAME in inputs) {
            "ONNX model inputs $inputs do not match contract [$INPUT_BAYER_NAME, $INPUT_ALPHA_NAME]"
        }
        require(OUTPUT_RGB_NAME in outputs) {
            "ONNX model outputs $outputs do not contain contract output '$OUTPUT_RGB_NAME'"
        }
    }

    /**
     * Runs a single forward pass on packed `(1, 4, 256, 256)` Bayer data and raw ratio `alpha`.
     */
    @Synchronized
    fun enhanceRaw(packedBayerNchw: FloatArray, alphaExposure: Float): InferenceResult {
        val ortEnv = env ?: throw IllegalStateException("ONNX engine is not initialized")
        val ortSession = session ?: throw IllegalStateException("ONNX model is not loaded: ${lastError ?: "unknown"}")

        val expectedInputCount = 4 * PACKED_H * PACKED_W
        require(packedBayerNchw.size == expectedInputCount) {
            "Expected $expectedInputCount floats for (1, 4, $PACKED_H, $PACKED_W), got ${packedBayerNchw.size}"
        }

        val bayerShape = longArrayOf(1, 4, PACKED_H.toLong(), PACKED_W.toLong())
        val alphaShape = longArrayOf(1, 1)

        OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(packedBayerNchw), bayerShape).use { bayerTensor ->
            OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(floatArrayOf(alphaExposure)), alphaShape).use { alphaTensor ->
                val inputs = mapOf(
                    INPUT_BAYER_NAME to bayerTensor,
                    INPUT_ALPHA_NAME to alphaTensor
                )
                val t0 = System.nanoTime()
                ortSession.run(inputs).use { outputs ->
                    val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
                    val outputValue = outputs.get(OUTPUT_RGB_NAME).orElseThrow {
                        IllegalStateException("Missing output tensor '$OUTPUT_RGB_NAME'")
                    } as OnnxTensor
                    val outBuf = outputValue.floatBuffer
                    val rgbArray = FloatArray(outBuf.remaining())
                    outBuf.get(rgbArray)
                    return InferenceResult(
                        rgbNchw = rgbArray,
                        width = OUTPUT_W,
                        height = OUTPUT_H,
                        latencyMs = elapsedMs,
                        provider = activeProvider,
                        modelName = MODEL_FILENAME
                    )
                }
            }
        }
    }

    fun getStatusMap(): Map<String, Any?> {
        return mapOf(
            "loaded" to isLoaded,
            "modelPath" to activeModelPath,
            "provider" to activeProvider,
            "inputNames" to listOf(INPUT_BAYER_NAME, INPUT_ALPHA_NAME),
            "outputName" to OUTPUT_RGB_NAME,
            "expectedRawSize" to RawBayerPacker.MODEL_INPUT_RAW_SIZE,
            "error" to lastError
        )
    }

    @Synchronized
    fun close() {
        try {
            session?.close()
        } catch (e: Exception) {
            Log.w(TAG, "Error closing ORT session", e)
        } finally {
            session = null
            isLoaded = false
            activeProvider = "NONE"
            activeModelPath = null
        }
    }
}
