package com.lumacam.lumacam

import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

/** Display-ready image: opaque ARGB pixels, row by row. */
class ArgbImage(val pixels: IntArray, val width: Int, val height: Int)

/**
 * Runs the fixed-size generator over a whole packed RAW frame: meter, amplify, tile, blend, colour-correct.
 * Has no Android dependency, so it is tested on the JVM.
 */
object RawPhotoEnhancer {
    const val MIN_CONDITIONING = 100f
    const val MAX_CONDITIONING = 300f

    /** Mean linear brightness the amplified frame is metered to at 0 EV. */
    const val TARGET_MEAN = 0.10f

    private const val TILE = RawBayerPacker.MODEL_PACKED_SIZE
    private const val OVERLAP = 32

    /** Packed tile `(4, 256, 256)` and conditioning value in, sRGB `(3, 512, 512)` out. */
    fun interface Model {
        fun run(tile: FloatArray, conditioning: Float): FloatArray
    }

    /** Input gain for the scene (OD-7): only what the photo needs, never below 1x. */
    fun meterGain(frame: PackedBayer, ev: Float): Float {
        var sum = 0.0
        for (v in frame.data) sum += v
        val mean = (sum / frame.data.size).toFloat()
        require(mean > 0f) { "RAW frame is completely black" }
        return (TARGET_MEAN / mean * 2f.pow(ev)).coerceIn(1f, MAX_CONDITIONING)
    }

    /** FiLM value (OD-7): the gain, kept inside the range the model was trained on. */
    fun conditioningFor(gain: Float): Float = gain.coerceIn(MIN_CONDITIONING, MAX_CONDITIONING)

    /** Evenly spread tile origins that cover `[0, size)` with at least [OVERLAP] shared cells. */
    internal fun tileStarts(size: Int): IntArray {
        require(size >= TILE) { "Frame side $size is smaller than one $TILE tile" }
        val count = ceil((size - TILE) / (TILE - OVERLAP).toFloat()).toInt() + 1
        return IntArray(count) { if (count == 1) 0 else (it * (size - TILE) / (count - 1f)).roundToInt() }
    }

    /** Returns planar sRGB `(3, 2 * height, 2 * width)` in `[0, 1]`. */
    fun enhance(frame: PackedBayer, gain: Float, model: Model): FloatArray {
        val plane = frame.width * frame.height
        val outW = 2 * frame.width
        val outPlane = 4 * plane
        val side = 2 * TILE
        val out = FloatArray(3 * outPlane)
        val weightSum = FloatArray(outPlane)
        // Tiles fade into each other, because per-tile normalization inside the model shifts brightness slightly
        val fade = FloatArray(side) { min(1f, min(it + 1, side - it) / (2f * OVERLAP)) }
        val tile = FloatArray(4 * TILE * TILE)
        val conditioning = conditioningFor(gain)

        for (top in tileStarts(frame.height)) for (left in tileStarts(frame.width)) {
            for (c in 0 until 4) for (y in 0 until TILE) {
                val src = c * plane + (top + y) * frame.width + left
                val dst = (c * TILE + y) * TILE
                for (x in 0 until TILE) {
                    tile[dst + x] = min(frame.data[src + x] * gain, RawBayerPacker.AMPLIFIED_INPUT_CEILING)
                }
            }
            val rgb = model.run(tile, conditioning)
            require(rgb.size == 3 * side * side) { "Model returned ${rgb.size} values, expected ${3 * side * side}" }
            for (y in 0 until side) {
                val dst = (2 * top + y) * outW + 2 * left
                for (x in 0 until side) {
                    val w = fade[y] * fade[x]
                    weightSum[dst + x] += w
                    for (c in 0 until 3) out[c * outPlane + dst + x] += w * rgb[(c * side + y) * side + x]
                }
            }
        }
        for (c in 0 until 3) for (i in 0 until outPlane) out[c * outPlane + i] /= weightSum[i]
        return out
    }

    /** The same RAW data with the same gain but no model: the honest "before" photo, linear RGB. */
    fun gainOnly(frame: PackedBayer, gain: Float): FloatArray {
        val plane = frame.width * frame.height
        val d = frame.data
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            out[i] = min(1f, d[i] * gain)
            out[plane + i] = min(1f, (d[plane + i] + d[3 * plane + i]) / 2f * gain)
            out[2 * plane + i] = min(1f, d[2 * plane + i] * gain)
        }
        return out
    }

    /**
     * Gray-World white balance and saturation, as in `model/postprocess/color_science.py`.
     * The model learned a Sony sensor's colours, so another sensor needs this to remove its cast.
     */
    fun toArgb(
        rgb: FloatArray,
        width: Int,
        height: Int,
        inputIsLinear: Boolean,
        awbStrength: Float,
        saturation: Float
    ): ArgbImage {
        val plane = width * height
        require(rgb.size == 3 * plane) { "Expected ${3 * plane} values, got ${rgb.size}" }
        val toLinear = FloatArray(LUT) { val v = it / (LUT - 1f); if (inputIsLinear) v else srgbToLinear(v) }
        fun linear(v: Float) = toLinear[(v.coerceIn(0f, 1f) * (LUT - 1) + 0.5f).toInt()]

        val sums = DoubleArray(3)
        var count = 0
        for (i in 0 until plane) {
            val r = linear(rgb[i]); val g = linear(rgb[plane + i]); val b = linear(rgb[2 * plane + i])
            if (max(r, max(g, b)) < 0.98f) { sums[0] += r.toDouble(); sums[1] += g.toDouble(); sums[2] += b.toDouble(); count++ }
        }
        val gray = sums.sum() / 3
        // Per-channel table: value -> white-balanced sRGB
        val tables = Array(3) { c ->
            val full = if (count > 0 && gray / count > 1e-6) (gray / (sums[c] + 1e-6 * count)).coerceIn(0.5, 2.0) else 1.0
            val gain = (1 + awbStrength * (full - 1)).toFloat()
            FloatArray(LUT) { linearToSrgb(min(1f, toLinear[it] * gain)) }
        }
        fun look(c: Int, v: Float) = tables[c][(v.coerceIn(0f, 1f) * (LUT - 1) + 0.5f).toInt()]

        val pixels = IntArray(plane)
        for (i in 0 until plane) {
            val r = look(0, rgb[i]); val g = look(1, rgb[plane + i]); val b = look(2, rgb[2 * plane + i])
            val hi = max(r, max(g, b)); val lo = min(r, min(g, b))
            // HSV saturation: scale distance from the brightest channel, without going below zero
            val k = if (hi - lo > 1e-6f) min(saturation, hi / (hi - lo)) else 1f
            pixels[i] = (0xFF shl 24) or (byte(hi - (hi - r) * k) shl 16) or (byte(hi - (hi - g) * k) shl 8) or
                byte(hi - (hi - b) * k)
        }
        return ArgbImage(pixels, width, height)
    }

    private const val LUT = 4096
    private fun byte(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
    private fun srgbToLinear(v: Float) = if (v <= 0.04045f) v / 12.92f else ((v + 0.055f) / 1.055f).pow(2.4f)
    private fun linearToSrgb(v: Float) = if (v <= 0.0031308f) v * 12.92f else 1.055f * v.pow(1 / 2.4f) - 0.055f
}
