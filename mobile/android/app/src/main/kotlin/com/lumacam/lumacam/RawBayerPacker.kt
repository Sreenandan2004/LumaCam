package com.lumacam.lumacam

import android.graphics.Bitmap
import android.hardware.camera2.CameraCharacteristics
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * Pure Kotlin Bayer RAW packer matching `model/datasets/raw_processing.py` and
 * `docs/api_specifications.md`.
 *
 * Contract:
 * - Output tensor layout: NCHW `(1, 4, H/2, W/2)` float32 in `[0, 1]`
 * - Channel order: `[R, G1, B, G2]` (channel 2 is Blue, channel 3 is second Green)
 * - Amplification: `min(max(raw - black, 0) / (white - black) * alpha, AMPLIFIED_INPUT_CEILING)`
 * - Crop coordinates are always even-aligned so the Bayer CFA phase is preserved.
 */
object RawBayerPacker {
    const val AMPLIFIED_INPUT_CEILING: Float = 1.0f
    const val MODEL_INPUT_RAW_SIZE: Int = 512
    const val MODEL_PACKED_SIZE: Int = MODEL_INPUT_RAW_SIZE / 2 // 256

    enum class BayerPattern {
        RGGB,
        BGGR,
        GRBG,
        GBRG;

        companion object {
            fun fromCamera2Arrangement(arrangement: Int?): BayerPattern {
                return when (arrangement) {
                    CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB -> RGGB
                    CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR -> BGGR
                    CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG -> GRBG
                    CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG -> GBRG
                    else -> throw IllegalArgumentException(
                        "Unsupported Camera2 color filter arrangement: $arrangement"
                    )
                }
            }
        }
    }

    /**
     * Packs an Android `RAW_SENSOR` (16-bit little-endian unsigned) buffer into a centered,
     * even-aligned `(1, 4, outH, outW)` NCHW float32 array ready for `input_bayer`.
     *
     * @param rawBuffer ByteBuffer from `Image.planes[0].buffer` (`ImageFormat.RAW_SENSOR`).
     * @param rowStride Row stride in bytes from `Image.planes[0].rowStride`.
     * @param srcWidth Full raw frame width in pixels.
     * @param srcHeight Full raw frame height in pixels.
     * @param blackLevels 4-element `[tl, tr, bl, br]` black-level pedestal from Camera2.
     * @param whiteLevel Sensor saturation ceiling from `SENSOR_INFO_WHITE_LEVEL`.
     * @param pattern Bayer CFA arrangement from `SENSOR_INFO_COLOR_FILTER_ARRANGEMENT`.
     * @param alpha Exposure ratio (`t_long / t_short`, trained range ~100..300).
     * @param cropRawSize Raw crop width/height (must be even and multiple of 32).
     */
    fun packRawSensorToNchw(
        rawBuffer: ByteBuffer,
        rowStride: Int,
        srcWidth: Int,
        srcHeight: Int,
        blackLevels: FloatArray,
        whiteLevel: Float,
        pattern: BayerPattern,
        alpha: Float,
        cropRawSize: Int = MODEL_INPUT_RAW_SIZE
    ): FloatArray {
        require(cropRawSize % 32 == 0) {
            "cropRawSize must be a multiple of 32 so H/2 and W/2 are multiples of 16, got $cropRawSize"
        }
        require(srcWidth >= cropRawSize && srcHeight >= cropRawSize) {
            "RAW_SENSOR frame (${srcWidth}x${srcHeight}) smaller than required ${cropRawSize}x${cropRawSize}"
        }
        require(blackLevels.size == 4) {
            "Expected 4 black-level values [tl, tr, bl, br], got ${blackLevels.size}"
        }
        require(alpha > 0f) { "alpha exposure ratio must be > 0, got $alpha" }

        // Even-aligned center crop keeps the Bayer CFA phase intact.
        val startX = ((srcWidth - cropRawSize) / 2) and 1.inv()
        val startY = ((srcHeight - cropRawSize) / 2) and 1.inv()

        val packedH = cropRawSize / 2
        val packedW = cropRawSize / 2
        val planeSize = packedH * packedW
        val out = FloatArray(4 * planeSize)

        val littleEndianBuf = rawBuffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val denomTl = max(1f, whiteLevel - blackLevels[0])
        val denomTr = max(1f, whiteLevel - blackLevels[1])
        val denomBl = max(1f, whiteLevel - blackLevels[2])
        val denomBr = max(1f, whiteLevel - blackLevels[3])

        for (py in 0 until packedH) {
            val ry = startY + py * 2
            val rowTopByte = ry * rowStride
            val rowBotByte = (ry + 1) * rowStride
            val outRow = py * packedW

            for (px in 0 until packedW) {
                val rx = startX + px * 2
                val byteOffsetX = rx * 2 // 16-bit RAW_SENSOR = 2 bytes/pixel

                val tlRaw = (littleEndianBuf.getShort(rowTopByte + byteOffsetX).toInt() and 0xFFFF).toFloat()
                val trRaw = (littleEndianBuf.getShort(rowTopByte + byteOffsetX + 2).toInt() and 0xFFFF).toFloat()
                val blRaw = (littleEndianBuf.getShort(rowBotByte + byteOffsetX).toInt() and 0xFFFF).toFloat()
                val brRaw = (littleEndianBuf.getShort(rowBotByte + byteOffsetX + 2).toInt() and 0xFFFF).toFloat()

                val tl = min(AMPLIFIED_INPUT_CEILING, max(0f, tlRaw - blackLevels[0]) / denomTl * alpha)
                val tr = min(AMPLIFIED_INPUT_CEILING, max(0f, trRaw - blackLevels[1]) / denomTr * alpha)
                val bl = min(AMPLIFIED_INPUT_CEILING, max(0f, blRaw - blackLevels[2]) / denomBl * alpha)
                val br = min(AMPLIFIED_INPUT_CEILING, max(0f, brRaw - blackLevels[3]) / denomBr * alpha)

                val r: Float
                val g1: Float
                val b: Float
                val g2: Float
                when (pattern) {
                    BayerPattern.RGGB -> { r = tl; g1 = tr; g2 = bl; b = br }
                    BayerPattern.BGGR -> { b = tl; g1 = tr; g2 = bl; r = br }
                    BayerPattern.GRBG -> { g1 = tl; r = tr; b = bl; g2 = br }
                    BayerPattern.GBRG -> { g1 = tl; b = tr; r = bl; g2 = br }
                }

                val idx = outRow + px
                out[idx] = r                        // Channel 0: R
                out[planeSize + idx] = g1           // Channel 1: G1
                out[2 * planeSize + idx] = b        // Channel 2: B
                out[3 * planeSize + idx] = g2       // Channel 3: G2
            }
        }
        return out
    }

    /**
     * Converts model output `enhanced_rgb` NCHW `(1, 3, H, W)` gamma-encoded sRGB in `[0, 1]`
     * directly into an ARGB_8888 Bitmap. Do NOT apply extra gamma encoding (per API spec § 3).
     */
    fun nchwRgbToBitmap(rgbNchw: FloatArray, width: Int, height: Int): Bitmap {
        val planeSize = width * height
        require(rgbNchw.size == 3 * planeSize) {
            "Expected ${3 * planeSize} floats for (1, 3, $height, $width), got ${rgbNchw.size}"
        }
        val pixels = IntArray(planeSize)
        for (i in 0 until planeSize) {
            val r = (rgbNchw[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
            val g = (rgbNchw[planeSize + i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
            val b = (rgbNchw[2 * planeSize + i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
            pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    }
}
