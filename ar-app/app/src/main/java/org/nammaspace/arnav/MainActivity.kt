package org.nammaspace.arnav

import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.View
import android.webkit.ConsoleMessage
import android.webkit.JavascriptInterface
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import org.json.JSONObject
import java.util.concurrent.Executors

/**
 * The twin: the web viewer's phone page (`<server>/?app=1#<scene>`, served by the laptop with
 * spacegen.arnav.server --web/--assets) full screen. It opens on the laptop's first scene, in the
 * middle of the map; the splat streams by block and level. When a route is planned there, the
 * page's "Navigate in AR" calls `NammaAR.start(json)` (see web-viewer src/app/bridge.ts), which
 * opens the AR screen to the same spot. The connect card shows only when the laptop is not
 * reachable; the address is remembered.
 */
class MainActivity : AppCompatActivity() {
    companion object { const val TAG = "NammaTwin" }

    private lateinit var twin: WebView
    private lateinit var card: View
    private lateinit var server: EditText
    private lateinit var message: TextView
    private val worker = Executors.newSingleThreadExecutor()
    private var scene = ""

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        setContentView(R.layout.activity_main)
        twin = findViewById(R.id.twin)
        card = findViewById(R.id.connect_card)
        server = findViewById(R.id.server)
        message = findViewById(R.id.connect_message)

        val prefs = getPreferences(MODE_PRIVATE)
        server.setText(prefs.getString("server", "http://10.0.2.2:8765"))   // 10.0.2.2 = the laptop, seen from the emulator
        findViewById<Button>(R.id.connect).setOnClickListener {
            prefs.edit().putString("server", address()).apply()
            connect()
        }

        // Debug builds can be inspected and driven from the laptop (chrome://inspect over adb).
        WebView.setWebContentsDebuggingEnabled(BuildConfig.DEBUG)
        twin.settings.javaScriptEnabled = true
        twin.settings.domStorageEnabled = true
        twin.settings.mediaPlaybackRequiresUserGesture = false
        twin.setBackgroundColor(getColor(R.color.bg))
        twin.addJavascriptInterface(ArBridge(), "NammaAR")
        twin.webChromeClient = object : WebChromeClient() {
            override fun onConsoleMessage(m: ConsoleMessage): Boolean {
                Log.i(TAG, "page ${m.messageLevel()}: ${m.message()} (${m.sourceId()}:${m.lineNumber()})")
                return true
            }
        }
        twin.webViewClient = object : WebViewClient() {
            override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
                if (request.isForMainFrame) showCard("Could not open the twin: ${error.description}")
            }
        }
        connect()
    }

    private fun address() = server.text.toString().trim().trimEnd('/')

    /** Ask the laptop for its scenes and open the first one. */
    private fun connect() {
        val base = address()
        message.text = "Connecting to $base…"
        worker.execute {
            try {
                val scenes = Api(base).scenes()
                if (scenes.isEmpty()) throw IllegalStateException("the laptop has no scenes")
                scene = scenes.first().first
                runOnUiThread {
                    card.visibility = View.GONE
                    twin.loadUrl("$base/?app=1&budget=${splatBudget()}#$scene")
                }
            } catch (e: Exception) {
                Log.w(TAG, "connect failed", e)
                runOnUiThread { showCard("Could not reach the laptop at $base (${e.javaClass.simpleName}: ${e.message ?: "no answer"}).") }
            }
        }
    }

    /**
     * Most splats the twin draws at once (the page's chunk LOD budget), by the phone's memory.
     * It must stay above the always-loaded coarse levels (about 0.16 M for New Home). The
     * emulator renders in software, so it gets the smallest. To be tuned on the real phone.
     */
    private fun splatBudget(): Int {
        if (Build.FINGERPRINT.contains("generic") || Build.HARDWARE.contains("ranchu")) return 300_000
        val memory = ActivityManager.MemoryInfo().also { (getSystemService(ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(it) }
        val gb = memory.totalMem / (1024.0 * 1024 * 1024)
        return when {
            gb < 4 -> 400_000
            gb < 6 -> 700_000
            else -> 1_000_000
        }
    }

    private fun showCard(text: String) {
        message.text = text
        card.visibility = View.VISIBLE
    }

    /** `NammaAR.start({"id", "label", "to_xy": [x, y]})` from the page: open the AR screen. */
    inner class ArBridge {
        @JavascriptInterface
        fun start(json: String) {
            val o = JSONObject(json)
            val to = o.getJSONArray("to_xy")
            startActivity(Intent(this@MainActivity, NavActivity::class.java)
                .putExtra(NavActivity.EXTRA_SERVER, address())
                .putExtra(NavActivity.EXTRA_SCENE, scene)
                .putExtra(NavActivity.EXTRA_PLACE_LABEL, o.optString("label", "Destination"))
                .putExtra(NavActivity.EXTRA_TO_X, to.getDouble(0))
                .putExtra(NavActivity.EXTRA_TO_Y, to.getDouble(1)))
        }
    }

    @Deprecated("Back goes back in the page first")
    override fun onBackPressed() {
        if (card.visibility == View.GONE && twin.canGoBack()) twin.goBack()
        else @Suppress("DEPRECATION") super.onBackPressed()
    }

    override fun onDestroy() {
        super.onDestroy()
        worker.shutdownNow()
        twin.destroy()
    }
}
