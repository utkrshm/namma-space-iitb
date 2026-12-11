package org.nammaspace.arnav

import android.opengl.GLES20
import android.opengl.Matrix

/**
 * Orange chevrons lying on the floor along the route, and a standing pin at the goal.
 * Geometry is built in the floor frame (metres, z up) and mapped to ARCore's world with
 * the current floor → ARCore transform every frame, so a better alignment moves it at once.
 */
class RouteRenderer {
    private var program = 0
    private val buffer = GlUtil.floats(3 * 6 * 64 + 3 * 12)
    private val mvp = FloatArray(16)

    // Chevron outline in (forward, left) metres: two arms meeting at the tip.
    private val chevron = arrayOf(
        floatArrayOf(0.20f, 0f), floatArrayOf(-0.05f, 0.25f), floatArrayOf(0.05f, 0f),
        floatArrayOf(-0.05f, 0.25f), floatArrayOf(-0.15f, 0.25f), floatArrayOf(0.05f, 0f),
        floatArrayOf(0.20f, 0f), floatArrayOf(0.05f, 0f), floatArrayOf(-0.05f, -0.25f),
        floatArrayOf(0.05f, 0f), floatArrayOf(-0.15f, -0.25f), floatArrayOf(-0.05f, -0.25f),
    )

    fun create() {
        program = GlUtil.program(
            "uniform mat4 uMvp; attribute vec3 aPos; void main(){ gl_Position = uMvp * vec4(aPos, 1.0); }",
            "precision mediump float; uniform vec4 uColor; void main(){ gl_FragColor = uColor; }",
        )
    }

    fun draw(
        view: FloatArray, projection: FloatArray, arcoreFromFloor: FloatArray,
        chevrons: List<Pair<XY, XY>>, goal: XY?, floorZ: Float = 0.02f,
    ) {
        val verts = ArrayList<Float>()
        fun add(x: Double, y: Double, z: Float) {
            val p = Mat4.transformPoint(arcoreFromFloor, x.toFloat(), y.toFloat(), z)
            verts.add(p[0]); verts.add(p[1]); verts.add(p[2])
        }
        for ((at, dir) in chevrons.take(64)) {
            val left = XY(-dir.y, dir.x)
            for (v in chevron) {
                val q = at + dir * v[0].toDouble() + left * v[1].toDouble()
                add(q.x, q.y, floorZ)
            }
        }
        val chevronCount = verts.size / 3
        if (goal != null) {
            // A flat diamond standing upright, facing both ways (no culling), 0.3 m to 1.5 m high.
            val pts = listOf(0.0 to 0.3f, 0.25 to 0.9f, 0.0 to 1.5f, -0.25 to 0.9f)
            for ((a, b, c) in listOf(Triple(0, 1, 2), Triple(0, 2, 3))) {
                for (k in listOf(a, b, c)) add(goal.x + pts[k].first, goal.y, pts[k].second)
            }
            for ((a, b, c) in listOf(Triple(0, 1, 2), Triple(0, 2, 3))) {
                for (k in listOf(a, b, c)) add(goal.x, goal.y + pts[k].first, pts[k].second)
            }
        }
        if (verts.isEmpty()) return
        buffer.position(0); buffer.put(verts.toFloatArray()); buffer.position(0)

        Matrix.multiplyMM(mvp, 0, projection, 0, view, 0)
        GLES20.glUseProgram(program)
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)
        GLES20.glDisable(GLES20.GL_CULL_FACE)
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(program, "uMvp"), 1, false, mvp, 0)
        val pos = GLES20.glGetAttribLocation(program, "aPos")
        GLES20.glVertexAttribPointer(pos, 3, GLES20.GL_FLOAT, false, 0, buffer)
        GLES20.glEnableVertexAttribArray(pos)
        val color = GLES20.glGetUniformLocation(program, "uColor")
        GLES20.glUniform4f(color, 0.941f, 0.541f, 0.298f, 0.92f)       // #f08a4c, the web viewer's route colour
        if (chevronCount > 0) GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, chevronCount)
        if (verts.size / 3 > chevronCount) {
            GLES20.glUniform4f(color, 0.431f, 0.906f, 0.847f, 0.95f)     // goal pin: the viewer's "you" teal, #6ee7d8
            GLES20.glDrawArrays(GLES20.GL_TRIANGLES, chevronCount, verts.size / 3 - chevronCount)
        }
        GLES20.glDisableVertexAttribArray(pos)
        GLES20.glDisable(GLES20.GL_BLEND)
    }
}
