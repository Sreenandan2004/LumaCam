package com.lumacam.lumacam

import com.lumacam.lumacam.RawBayerPacker.BayerPattern
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class RawPhotoEnhancerTest {
    private val black = floatArrayOf(64f, 64f, 64f, 64f)

    /** RAW frame whose 2x2 cell is `[tl, tr, bl, br]` everywhere, with padding at the end of each row. */
    private fun rawFrame(size: Int, cell: IntArray): Pair<ByteBuffer, Int> {
        val stride = size * 2 + 16
        val buffer = ByteBuffer.allocate(stride * size).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until size) for (x in 0 until size) {
            buffer.putShort(y * stride + x * 2, cell[(y and 1) * 2 + (x and 1)].toShort())
        }
        return buffer to stride
    }

    private fun flatFrame(w: Int, h: Int, value: Float) = PackedBayer(FloatArray(4 * w * h) { value }, w, h)

    @Test
    fun packFrame_ordersChannelsForEveryPattern_atAnyBinAndZoom() {
        // R=164, G1=264, B=364, G2=464, placed as [tl, tr, bl, br]
        val cells = mapOf(
            BayerPattern.RGGB to intArrayOf(164, 264, 464, 364),
            BayerPattern.BGGR to intArrayOf(364, 264, 464, 164),
            BayerPattern.GRBG to intArrayOf(264, 164, 364, 464),
            BayerPattern.GBRG to intArrayOf(264, 364, 164, 464)
        )
        for ((pattern, cell) in cells) for ((bin, zoom) in listOf(1 to 1f, 2 to 1f, 1 to 1.7f)) {
            val (buffer, stride) = rawFrame(1030, cell)
            val p = RawBayerPacker.packFrame(buffer, stride, 1030, 1030, black, 1064f, pattern, bin, zoom)
            val plane = p.width * p.height
            val means = FloatArray(4) { c -> p.data.copyOfRange(c * plane, (c + 1) * plane).average().toFloat() }
            assertArrayEquals("$pattern bin=$bin zoom=$zoom", floatArrayOf(0.1f, 0.2f, 0.3f, 0.4f), means, 1e-4f)
        }
    }

    @Test
    fun gain_isOnlyWhatThePhotoNeeds_whileConditioningStaysInTrainedRange() {
        val bright = RawPhotoEnhancer.meterGain(flatFrame(256, 256, 0.02f), 0f)
        assertEquals(RawPhotoEnhancer.TARGET_MEAN / 0.02f, bright, 1e-2f)
        assertEquals(100f, RawPhotoEnhancer.conditioningFor(bright), 0f)
        assertEquals(2 * bright, RawPhotoEnhancer.meterGain(flatFrame(256, 256, 0.02f), 1f), 1e-2f)

        val dark = RawPhotoEnhancer.meterGain(flatFrame(256, 256, 1e-6f), 0f)
        assertEquals(300f, dark, 0f)
        assertEquals(300f, RawPhotoEnhancer.conditioningFor(dark), 0f)
        assertEquals(1f, RawPhotoEnhancer.meterGain(flatFrame(256, 256, 0.9f), 0f), 0f)
        assertThrows(IllegalArgumentException::class.java) { RawPhotoEnhancer.meterGain(flatFrame(256, 256, 0f), 0f) }
    }

    @Test
    fun enhance_rebuildsTheWholeFrameWithoutSeamsOrGaps() {
        val w = 510; val h = 384
        val frame = PackedBayer(FloatArray(4 * w * h) { val i = it % (w * h); (i % w + i / w) / 2000f }, w, h)
        // Stand-in model: each output pixel copies the red cell above it
        val out = RawPhotoEnhancer.enhance(frame, 2f) { tile, conditioning ->
            assertEquals(100f, conditioning, 0f)
            FloatArray(3 * 512 * 512) { val i = it % (512 * 512); tile[(i / 512 / 2) * 256 + (i % 512) / 2] }
        }
        assertEquals(3 * 4 * w * h, out.size)
        for (y in 0 until 2 * h) for (x in 0 until 2 * w) {
            assertEquals(2f * (x / 2 + y / 2) / 2000f, out[y * 2 * w + x], 1e-4f)
        }
    }

    @Test
    fun tiles_coverTheFrameEdgeToEdge() {
        for (size in listOf(256, 257, 480, 481, 768, 1020)) {
            val starts = RawPhotoEnhancer.tileStarts(size)
            assertEquals(0, starts.first())
            assertEquals(size - 256, starts.last())
            assertTrue(starts.toList().zipWithNext().all { (a, b) -> b - a <= 256 - 32 })
        }
    }

    @Test
    fun colour_neutralizesACastAndKeepsGrayUnchanged() {
        val gray = RawPhotoEnhancer.toArgb(FloatArray(3 * 4) { 0.5f }, 2, 2, false, 0.5f, 1.15f)
        assertTrue(gray.pixels.all { it == 0xFF808080.toInt() })
        val cast = RawPhotoEnhancer.toArgb(FloatArray(3 * 4) { if (it in 4..7) 0.3f else 0.2f }, 2, 2, true, 1f, 1f)
        val p = cast.pixels[0]
        assertEquals((p shr 16) and 0xFF, (p shr 8) and 0xFF)
        assertEquals(p and 0xFF, (p shr 8) and 0xFF)
    }
}
