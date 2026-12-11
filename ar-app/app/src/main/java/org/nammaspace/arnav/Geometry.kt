package org.nammaspace.arnav

import kotlin.math.hypot
import kotlin.math.sqrt

/**
 * Small 4×4 helpers. Matrices are FloatArray(16) in OpenGL's column-major order
 * (element row r, column c at index c * 4 + r), like ARCore's Pose.toMatrix.
 *
 * Frames: ARCore world (metres, +Y up); floor frame of the scene (metres, x/y on the floor,
 * z up, floor at z = 0). The server sends floor ↔ ARCore transforms row-major; [fromRowMajor]
 * converts them.
 */
object Mat4 {
    fun fromRowMajor(rows: List<List<Double>>): FloatArray {
        val m = FloatArray(16)
        for (r in 0 until 4) for (c in 0 until 4) m[c * 4 + r] = rows[r][c].toFloat()
        return m
    }

    fun transformPoint(m: FloatArray, x: Float, y: Float, z: Float): FloatArray = floatArrayOf(
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )

    /** Translation part (camera position when m is a camera-to-world pose). */
    fun position(m: FloatArray) = floatArrayOf(m[12], m[13], m[14])

    /**
     * OpenGL projection for a pinhole image (fx, fy, cx, cy in pixels of a width × height image)
     * drawn centre-cropped to fill a viewport, so drawn 3D points line up with the image pixels.
     */
    fun projectionForImage(
        fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int,
        viewWidth: Int, viewHeight: Int, near: Float = 0.05f, far: Float = 100f,
    ): FloatArray {
        val s = maxOf(viewWidth.toFloat() / width, viewHeight.toFloat() / height)
        val offX = (viewWidth - width * s) / 2f
        val offY = (viewHeight - height * s) / 2f
        val p = FloatArray(16)
        p[0] = 2f * s * fx / viewWidth
        p[8] = 1f - 2f * (s * cx + offX) / viewWidth
        p[5] = 2f * s * fy / viewHeight
        p[9] = 2f * (s * cy + offY) / viewHeight - 1f
        p[10] = -(far + near) / (far - near)
        p[14] = -2f * far * near / (far - near)
        p[11] = -1f
        return p
    }
}

/** A floor-frame point in metres. */
data class XY(val x: Double, val y: Double) {
    operator fun minus(o: XY) = XY(x - o.x, y - o.y)
    operator fun plus(o: XY) = XY(x + o.x, y + o.y)
    operator fun times(k: Double) = XY(x * k, y * k)
    fun length() = hypot(x, y)
    fun dot(o: XY) = x * o.x + y * o.y
}

/** Distance from p to segment ab, and the parameter t ∈ [0, 1] of the closest point. */
fun closestOnSegment(p: XY, a: XY, b: XY): Pair<Double, Double> {
    val ab = b - a
    val len2 = ab.dot(ab)
    val t = if (len2 < 1e-12) 0.0 else ((p - a).dot(ab) / len2).coerceIn(0.0, 1.0)
    return (p - (a + ab * t)).length() to t
}

fun normalize(x: Double, y: Double): XY {
    val n = sqrt(x * x + y * y)
    return if (n < 1e-12) XY(0.0, 0.0) else XY(x / n, y / n)
}
