package org.nammaspace.arnav

import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.Image
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import java.io.ByteArrayOutputStream
import java.nio.FloatBuffer

/** Live camera and tracking from ARCore. The CPU image (about 640×480) is what gets localised. */
class ArCoreSource(private val context: Context) : FrameSource {
    val session = Session(context)
    private val background = BackgroundRenderer()
    private var frame: Frame? = null
    private var displayRotation = 0
    private val ndcQuad: FloatBuffer = GlUtil.floats(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
    private val sensorOrientation: Int

    init {
        val config = Config(session)
        config.updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
        config.focusMode = Config.FocusMode.AUTO
        config.planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
        config.lightEstimationMode = Config.LightEstimationMode.DISABLED
        session.configure(config)
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        sensorOrientation = manager.getCameraCharacteristics(session.cameraConfig.cameraId)
            .get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
    }

    override fun onSurfaceCreated() {
        background.create()
        session.setCameraTextureName(background.textureId)
    }

    override fun onSurfaceChanged(width: Int, height: Int, displayRotation: Int) {
        this.displayRotation = displayRotation
        session.setDisplayGeometry(displayRotation, width, height)
    }

    override fun update(): FrameState? {
        val f = try { session.update() } catch (e: Exception) { return null }
        frame = f
        if (f.hasDisplayGeometryChanged()) {
            val out = GlUtil.floats(8)
            f.transformCoordinates2d(Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES, ndcQuad, Coordinates2d.TEXTURE_NORMALIZED, out)
            val uv = FloatArray(8); out.position(0); out.get(uv)
            background.setUv(uv)
        }
        if (f.timestamp == 0L) return null
        background.draw()
        val camera = f.camera
        val view = FloatArray(16).also { camera.getViewMatrix(it, 0) }
        val projection = FloatArray(16).also { camera.getProjectionMatrix(it, 0, 0.05f, 100f) }
        val pose = FloatArray(16).also { camera.displayOrientedPose.toMatrix(it, 0) }
        val tracking = camera.trackingState == TrackingState.TRACKING
        val status = if (tracking) "tracking" else "tracking: ${camera.trackingFailureReason.name.lowercase()}"
        return FrameState(view, projection, pose, tracking, status)
    }

    override fun capture(): Capture? {
        val f = frame ?: return null
        if (f.camera.trackingState != TrackingState.TRACKING) return null
        val image = try { f.acquireCameraImage() } catch (e: NotYetAvailableException) { return null }
        val jpeg = image.use { toJpeg(it) }
        val k = f.camera.imageIntrinsics
        val focal = k.focalLength
        val centre = k.principalPoint
        val intrinsics = floatArrayOf(focal[0], focal[1], centre[0], centre[1])
        val pose = FloatArray(16).also { f.camera.pose.toMatrix(it, 0) }   // sensor-aligned camera
        // Rotate the sensor image upright for the server (the map's photos are upright).
        val rotateCw = (sensorOrientation - displayRotation * 90 + 360) % 360
        return Capture(jpeg, intrinsics, pose, rotateCw)
    }

    override fun resume() = session.resume()
    override fun pause() = session.pause()
    override fun close() = session.close()

    private fun toJpeg(image: Image): ByteArray {
        val w = image.width
        val h = image.height
        val nv21 = ByteArray(w * h * 3 / 2)
        val y = image.planes[0]
        var o = 0
        for (row in 0 until h) {
            val b = y.buffer
            b.position(row * y.rowStride)
            b.get(nv21, o, w)
            o += w
        }
        val u = image.planes[1]
        val v = image.planes[2]
        for (row in 0 until h / 2) for (col in 0 until w / 2) {
            nv21[o++] = v.buffer.get(row * v.rowStride + col * v.pixelStride)
            nv21[o++] = u.buffer.get(row * u.rowStride + col * u.pixelStride)
        }
        val out = ByteArrayOutputStream()
        YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), 85, out)
        return out.toByteArray()
    }
}
