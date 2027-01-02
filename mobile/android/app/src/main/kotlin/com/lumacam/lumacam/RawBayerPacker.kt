package com.lumacam.lumacam

import android.hardware.camera2.CameraCharacteristics
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

/** Packed Bayer frame, planar `[R, G1, B, G2]`, each plane `height x width`, linear in `[0, 1]`, not amplified. */
class PackedBayer(val data: FloatArray, val width: Int, val height: Int)

/**
 * Bayer RAW packer matching `model/datasets/raw_processing.py` and `docs/api_specifications.md` § 2.1.
 * Channel 2 is Blue and channel 3 is the second Green. Amplification happens in [RawPhotoEnhancer].
 */
object RawBayerPacker {
    const val AMPLIFIED_INPUT_CEILING: Float = 1.0f
    const val MODEL_INPUT_RAW_SIZE: Int = 512
    const val MODEL_PACKED_SIZE: Int = MODEL_INPUT_RAW_SIZE / 2 // 256

    /** Index of R, G1, B, G2 within the 2x2 CFA cell `[tl, tr, bl, br]`. */
    enum class BayerPattern(internal val cellIndex: IntArray) {
        RGGB(intArrayOf(0, 1, 3, 2)),
        BGGR(intArrayOf(3, 1, 0, 2)),
        GRBG(intArrayOf(1, 0, 2, 3)),
        GBRG(intArrayOf(2, 0, 1, 3));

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
     * Packs a centered crop of a `RAW_SENSOR` frame, averaging `bin x bin` same-colour cells.
     *
     * @param rawBuffer 16-bit little-endian buffer from `Image.planes[0].buffer`.
     * @param rowStride Row stride in bytes.
     * @param blackLevels `[tl, tr, bl, br]` black level from Camera2.
     * @param zoom Centered crop factor: RAW frames ignore `SCALER_CROP_REGION`, so zoom is applied here.
     */
    fun packFrame(
        rawBuffer: ByteBuffer,
        rowStride: Int,
        srcWidth: Int,
        srcHeight: Int,
        blackLevels: FloatArray,
        whiteLevel: Float,
        pattern: BayerPattern,
        bin: Int,
        zoom: Float = 1f
    ): PackedBayer {
        require(bin >= 1) { "bin must be >= 1, got $bin" }
        require(zoom >= 1f) { "zoom must be >= 1, got $zoom" }
        require(blackLevels.size == 4) { "Expected 4 black levels [tl, tr, bl, br], got ${blackLevels.size}" }
        require(whiteLevel > blackLevels.max()) { "white level $whiteLevel must exceed black ${blackLevels.max()}" }

        // Keep at least one model tile, whatever the zoom
        val cellPx = 2 * bin
        val outW = max((srcWidth / zoom).toInt() / cellPx, MODEL_PACKED_SIZE)
        val outH = max((srcHeight / zoom).toInt() / cellPx, MODEL_PACKED_SIZE)
        require(outW * cellPx <= srcWidth && outH * cellPx <= srcHeight) {
            "RAW frame ${srcWidth}x$srcHeight is smaller than one ${MODEL_PACKED_SIZE * cellPx} px tile"
        }
        // Even start keeps the Bayer colour order
        val startX = ((srcWidth - outW * cellPx) / 2) and 1.inv()
        val startY = ((srcHeight - outH * cellPx) / 2) and 1.inv()

        val plane = outW * outH
        val out = FloatArray(4 * plane)
        val channelOfCell = IntArray(4)
        pattern.cellIndex.forEachIndexed { channel, cell -> channelOfCell[cell] = channel }
        val scale = FloatArray(4) { 1f / ((whiteLevel - blackLevels[it]) * bin * bin) }

        val shorts = rawBuffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val row = ShortArray(outW * cellPx)
        for (y in 0 until outH * cellPx) {
            shorts.position((startY + y) * rowStride + startX * 2)
            shorts.slice().order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(row)
            val outRow = (y / cellPx) * outW
            for (x in row.indices) {
                val cell = (y and 1) * 2 + (x and 1)
                val signal = max(0f, (row[x].toInt() and 0xFFFF) - blackLevels[cell])
                out[channelOfCell[cell] * plane + outRow + x / cellPx] += signal * scale[cell]
            }
        }
        return PackedBayer(out, outW, outH)
    }
}
