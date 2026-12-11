package org.nammaspace.arnav

/** One rendered camera frame: matrices for drawing over it, and the camera pose. */
class FrameState(
    val view: FloatArray,          // ARCore world → GL camera (for drawing)
    val projection: FloatArray,
    val cameraPose: FloatArray,    // GL camera → ARCore world (position = Mat4.position)
    val tracking: Boolean,
    val status: String,
)

/** A photo to localise: JPEG, pinhole intrinsics in its pixels, its ARCore camera pose. */
class Capture(val jpeg: ByteArray, val intrinsics: FloatArray, val arcoreFromCamera: FloatArray, val rotateCw: Int)

/** Where camera frames and poses come from: ARCore on the phone. All calls on the GL thread except pause/resume. */
interface FrameSource {
    fun onSurfaceCreated()
    fun onSurfaceChanged(width: Int, height: Int, displayRotation: Int)
    /** Draws the camera image as the background and returns the frame's state (null: nothing yet). */
    fun update(): FrameState?
    /** A photo of the latest frame for the server, or null if none is available now. */
    fun capture(): Capture?
    fun resume() {}
    fun pause() {}
    fun close() {}
}
