package org.nammaspace.arnav

import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

/** Client of the laptop server (spacegen.arnav.server). Blocking: call from a background thread. */
class Api(baseUrl: String) {
    val base = baseUrl.trimEnd('/')

    data class Localized(
        val ok: Boolean, val reason: String, val inliers: Int, val seconds: Double,
        val accepted: Boolean, val samples: Int, val scale: Double, val residualM: Double,
        val arcoreFromFloor: FloatArray?, val floorFromArcore: FloatArray?,
    )
    data class Route(val found: Boolean, val reason: String, val polyline: List<XY>, val lengthM: Double, val goal: XY?, val label: String)

    fun scenes(): List<Pair<String, String>> {
        val arr = JSONArray(get("/scenes").decodeToString())
        return (0 until arr.length()).map { arr.getJSONObject(it).let { o -> o.getString("id") to o.optString("title", o.getString("id")) } }
    }

    fun localize(
        scene: String, session: String, jpeg: ByteArray, intrinsics: FloatArray,
        arcoreFromCamera: FloatArray, rotateCw: Int, reset: Boolean,
    ): Localized {
        val meta = JSONObject()
            .put("scene", scene).put("session", session).put("reset", reset).put("rotate_cw", rotateCw)
            .put("intrinsics", JSONArray(intrinsics.map { it.toDouble() }))
            .put("arcore_from_camera", JSONArray(arcoreFromCamera.map { it.toDouble() }))
        val o = JSONObject(postMultipart("/localize", meta.toString(), jpeg).decodeToString())
        val alignment = o.optJSONObject("alignment")
        return Localized(
            o.optBoolean("ok"), o.optString("reason"), o.optInt("inliers"),
            o.optDouble("server_seconds", 0.0),
            alignment?.optBoolean("accepted") ?: false, alignment?.optInt("samples") ?: 0,
            alignment?.optDouble("scale", 1.0) ?: 1.0, alignment?.optDouble("residual_m_max", 0.0) ?: 0.0,
            o.optJSONArray("arcore_from_floor")?.let { matrix(it) },
            o.optJSONArray("floor_from_arcore")?.let { matrix(it) },
        )
    }

    /** Route from [from] to the spot [to] (floor frame, metres): where the twin's route to the place ends. */
    fun route(scene: String, from: XY, to: XY): Route {
        val body = JSONObject().put("scene", scene).put("from_xy", JSONArray(listOf(from.x, from.y)))
            .put("to_xy", JSONArray(listOf(to.x, to.y)))
        val o = JSONObject(post("/route", body.toString()).decodeToString())
        val poly = o.optJSONArray("polyline_floor_m")
        val points = if (poly == null) emptyList() else (0 until poly.length()).map { xy(poly.getJSONArray(it)) }
        return Route(
            o.optBoolean("found"), o.optString("reason"), points, o.optDouble("length_m", 0.0),
            o.optJSONArray("goal_xy")?.let { xy(it) }, o.optJSONObject("target")?.optString("label") ?: "",
        )
    }


    // ---------------------------------------------------------------------------- HTTP

    private fun get(path: String): ByteArray = request(path, "GET", null, null)

    private fun post(path: String, json: String): ByteArray = request(path, "POST", "application/json", json.toByteArray())

    private fun postMultipart(path: String, meta: String, jpeg: ByteArray): ByteArray {
        val boundary = "----nammaspace" + System.nanoTime()
        val out = ByteArrayOutputStream()
        fun line(s: String) = out.write((s + "\r\n").toByteArray())
        line("--$boundary"); line("Content-Disposition: form-data; name=\"meta\""); line(""); line(meta)
        line("--$boundary"); line("Content-Disposition: form-data; name=\"image\"; filename=\"frame.jpg\"")
        line("Content-Type: image/jpeg"); line(""); out.write(jpeg); line("")
        line("--$boundary--")
        return request(path, "POST", "multipart/form-data; boundary=$boundary", out.toByteArray())
    }

    private fun request(path: String, method: String, type: String?, body: ByteArray?): ByteArray {
        val conn = URL(base + path).openConnection() as HttpURLConnection
        try {
            conn.requestMethod = method
            conn.connectTimeout = 4000
            conn.readTimeout = 15000
            if (body != null) {
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", type)
                conn.setFixedLengthStreamingMode(body.size)
                conn.outputStream.use { it.write(body) }
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val bytes = stream?.use { it.readBytes() } ?: ByteArray(0)
            if (code !in 200..299) throw RuntimeException("HTTP $code: ${bytes.decodeToString().take(200)}")
            return bytes
        } finally {
            conn.disconnect()
        }
    }

    private fun enc(s: String) = URLEncoder.encode(s, "UTF-8").replace("+", "%20")
    private fun xy(a: JSONArray) = XY(a.getDouble(0), a.getDouble(1))
    private fun floats(a: JSONArray) = FloatArray(a.length()) { a.getDouble(it).toFloat() }
    private fun matrix(a: JSONArray) = Mat4.fromRowMajor((0 until 4).map { r -> (0 until 4).map { c -> a.getJSONArray(r).getDouble(c) } })
}
