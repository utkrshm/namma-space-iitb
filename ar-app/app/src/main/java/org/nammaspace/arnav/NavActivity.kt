package org.nammaspace.arnav

import android.Manifest
import android.content.pm.PackageManager
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import com.google.ar.core.ArCoreApk
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * The AR view, opened from the twin's "Navigate in AR" with the spot the twin's route ends at
 * (floor frame, metres). Loop: track (ARCore) → every few seconds send a photo to /localize
 * (the server fits floor ↔ ARCore) → plan a route from the current floor position to that spot
 * → draw chevrons on the floor and update the instruction, re-planning when off route.
 */
class NavActivity : AppCompatActivity(), GLSurfaceView.Renderer {
    companion object {
        const val TAG = "NammaAR"
        const val EXTRA_SERVER = "server"; const val EXTRA_SCENE = "scene"
        const val EXTRA_PLACE_LABEL = "placeLabel"; const val EXTRA_TO_X = "toX"; const val EXTRA_TO_Y = "toY"
    }

    private lateinit var surface: GLSurfaceView
    private lateinit var status: TextView
    private lateinit var instruction: TextView
    private lateinit var remaining: TextView
    private lateinit var api: Api
    private lateinit var scene: String
    private lateinit var target: XY
    private var source: FrameSource? = null
    private val routeRenderer = RouteRenderer()
    private val worker = Executors.newSingleThreadExecutor()
    private val busy = AtomicBoolean(false)
    private val session = UUID.randomUUID().toString().take(8)
    private var installRequested = false
    private var viewW = 1; private var viewH = 1

    @Volatile private var arcoreFromFloor: FloatArray? = null
    @Volatile private var floorFromArcore: FloatArray? = null
    @Volatile private var navigator: Navigator? = null
    @Volatile private var goal: XY? = null
    @Volatile private var acceptedSamples = 0
    @Volatile private var lastLocalizeInfo = ""
    @Volatile private var needReset = true
    private var lastLocalizeMs = 0L
    private var lastRouteMs = 0L
    private var lastHudMs = 0L

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        setContentView(R.layout.activity_nav)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        api = Api(intent.getStringExtra(EXTRA_SERVER)!!)
        scene = intent.getStringExtra(EXTRA_SCENE)!!
        target = XY(intent.getDoubleExtra(EXTRA_TO_X, 0.0), intent.getDoubleExtra(EXTRA_TO_Y, 0.0))
        status = findViewById(R.id.status)
        instruction = findViewById(R.id.instruction)
        remaining = findViewById(R.id.remaining)
        findViewById<TextView>(R.id.destination).text = intent.getStringExtra(EXTRA_PLACE_LABEL) ?: "Destination"
        findViewById<TextView>(R.id.relocalize).setOnClickListener { needReset = true; acceptedSamples = 0; lastLocalizeMs = 0 }
        findViewById<TextView>(R.id.back).setOnClickListener { finish() }
        surface = findViewById(R.id.surface)
        surface.preserveEXGLContextOnPause()
        surface.setEGLContextClientVersion(2)
        surface.setEGLConfigChooser(8, 8, 8, 8, 16, 0)
        surface.setRenderer(this)
        surface.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
    }

    private fun GLSurfaceView.preserveEXGLContextOnPause() { preserveEGLContextOnPause = true }

    override fun onResume() {
        super.onResume()
        if (source == null) {
            if (ActivityCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 1)
                return
            }
            try {
                if (ArCoreApk.getInstance().requestInstall(this, !installRequested) == ArCoreApk.InstallStatus.INSTALL_REQUESTED) {
                    installRequested = true
                    return
                }
                source = ArCoreSource(this)
            } catch (e: Exception) {
                Log.w(TAG, "ARCore unavailable", e)
                Toast.makeText(this, "AR is not available on this phone (${e.javaClass.simpleName}${e.message?.let { ": $it" } ?: ""})", Toast.LENGTH_LONG).show()
                finish(); return
            }
        }
        try { source?.resume() } catch (e: Exception) { status.text = "Camera: ${e.message}" }
        surface.onResume()
    }

    override fun onPause() {
        super.onPause()
        surface.onPause()
        source?.pause()
    }

    override fun onDestroy() {
        super.onDestroy()
        worker.shutdownNow()
        source?.close()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, results)
        if (results.firstOrNull() != PackageManager.PERMISSION_GRANTED) { Toast.makeText(this, "Camera permission is needed", Toast.LENGTH_LONG).show(); finish() }
    }

    // ------------------------------------------------------------------------- GL thread

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.027f, 0.031f, 0.039f, 1f)   // the web viewer's background, #07080a
        routeRenderer.create()
        source?.onSurfaceCreated()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewW = width; viewH = height
        GLES20.glViewport(0, 0, width, height)
        @Suppress("DEPRECATION")
        source?.onSurfaceChanged(width, height, windowManager.defaultDisplay.rotation)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val src = source ?: return
        val state = src.update() ?: return
        val now = SystemClock.elapsedRealtime()

        // Localise: often until two photos agree, then every 4 s to correct drift.
        val interval = if (acceptedSamples < 2) 1500L else 4000L
        if (state.tracking && !busy.get() && now - lastLocalizeMs > interval) {
            src.capture()?.let { capture -> lastLocalizeMs = now; localize(capture) }
        }

        val toFloor = floorFromArcore
        val toArcore = arcoreFromFloor
        var progress: Navigator.Progress? = null
        var userXY: XY? = null
        if (toFloor != null && toArcore != null) {
            val p = Mat4.position(state.cameraPose)
            val f = Mat4.transformPoint(toFloor, p[0], p[1], p[2])
            userXY = XY(f[0].toDouble(), f[1].toDouble())
            val nav = navigator
            if (nav == null || (nav.progress(userXY).offRoute && now - lastRouteMs > 3000)) {
                if (now - lastRouteMs > 3000) { lastRouteMs = now; plan(userXY) }
            }
            navigator?.let { n ->
                progress = n.progress(userXY)
                routeRenderer.draw(state.view, state.projection, toArcore, if (progress!!.arrived) emptyList() else n.chevrons(progress!!.alongM), goal)
            }
        }

        if (now - lastHudMs > 200) {
            lastHudMs = now
            val pr = progress
            val nav = navigator
            val align = if (toFloor == null) "finding your position" else "located"
            runOnUiThread {
                status.text = listOf(state.status, align, lastLocalizeInfo).filter { it.isNotEmpty() }.joinToString(" · ")
                instruction.text = when {
                    toFloor == null -> "Look around the room slowly"
                    nav == null || pr == null -> "Planning the route…"
                    else -> nav.instruction(pr)
                }
                remaining.text = when {
                    toFloor == null -> "Matching the camera view to the twin"
                    pr == null || pr.arrived -> ""
                    else -> "%.0f m to go".format(pr.remainingM)
                }
            }
        }
    }

    private fun localize(capture: Capture) {
        busy.set(true)
        val reset = needReset
        worker.execute {
            try {
                val r = api.localize(scene, session, capture.jpeg, capture.intrinsics, capture.arcoreFromCamera, capture.rotateCw, reset)
                if (reset) needReset = false
                lastLocalizeInfo = if (r.ok) "loc ${r.inliers} pts %.1fs".format(r.seconds) else "loc: ${r.reason}"
                if (r.ok && r.accepted) acceptedSamples = r.samples
                if (r.arcoreFromFloor != null && r.floorFromArcore != null) {
                    arcoreFromFloor = r.arcoreFromFloor
                    floorFromArcore = r.floorFromArcore
                }
                Log.i(TAG, "localize ok=${r.ok} inliers=${r.inliers} accepted=${r.accepted} samples=${r.samples} scale=${r.scale} residual=${r.residualM}")
            } catch (e: Exception) {
                lastLocalizeInfo = "server: ${e.message?.take(60)}"
                Log.w(TAG, "localize failed", e)
            } finally {
                busy.set(false)
            }
        }
    }

    private fun plan(from: XY) {
        worker.execute {
            try {
                val r = api.route(scene, from, target)
                if (r.found) {
                    navigator = Navigator(r.polyline)
                    goal = r.goal
                    Log.i(TAG, "route %.1f m, %d points from %.2f,%.2f".format(r.lengthM, r.polyline.size, from.x, from.y))
                } else {
                    lastLocalizeInfo = "route: ${r.reason}"
                }
            } catch (e: Exception) {
                lastLocalizeInfo = "route: ${e.message?.take(60)}"
            }
        }
    }
}
