package org.nammaspace.arnav

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.roundToInt

/**
 * Follows a route given in the floor frame: progress, distance left, next turn, when to
 * re-plan, and where the floor chevrons go. Pure Kotlin (no Android), unit-tested.
 */
class Navigator(
    polyline: List<XY>,
    val offRouteM: Double = 1.5,
    val arriveM: Double = 0.8,
    val chevronStepM: Double = 0.5,
    val chevronAheadM: Double = 8.0,
) {
    val points: List<XY> = polyline
    private val cumulative: DoubleArray = DoubleArray(points.size).also { c ->
        for (i in 1 until points.size) c[i] = c[i - 1] + (points[i] - points[i - 1]).length()
    }
    val lengthM: Double get() = cumulative.lastOrNull() ?: 0.0

    data class Progress(
        val alongM: Double,          // distance walked along the route
        val offsetM: Double,         // distance from the route
        val remainingM: Double,
        val arrived: Boolean,
        val offRoute: Boolean,
        val nextTurn: String,        // "left", "right", "straight", "arrive"
        val nextTurnInM: Double,
    )

    fun progress(at: XY): Progress {
        if (points.size < 2) return Progress(0.0, 0.0, 0.0, true, false, "arrive", 0.0)
        var best = Double.MAX_VALUE
        var along = 0.0
        for (i in 0 until points.size - 1) {
            val (d, t) = closestOnSegment(at, points[i], points[i + 1])
            if (d < best) {
                best = d
                along = cumulative[i] + t * (cumulative[i + 1] - cumulative[i])
            }
        }
        val remaining = (lengthM - along).coerceAtLeast(0.0)
        val (turn, turnAt) = nextTurn(along)
        return Progress(
            along, best, remaining,
            arrived = remaining < arriveM && best < offRouteM,
            offRoute = best > offRouteM,
            nextTurn = turn, nextTurnInM = (turnAt - along).coerceAtLeast(0.0),
        )
    }

    /** First vertex after [along] where the route bends by more than 30°. */
    private fun nextTurn(along: Double): Pair<String, Double> {
        for (i in 1 until points.size - 1) {
            if (cumulative[i] <= along + 0.3) continue
            val a = points[i] - points[i - 1]
            val b = points[i + 1] - points[i]
            val angle = Math.toDegrees(atan2(a.x * b.y - a.y * b.x, a.dot(b)))
            if (abs(angle) > 30) return (if (angle > 0) "left" else "right") to cumulative[i]
        }
        return "arrive" to lengthM
    }

    /** Point and heading (unit vector) at distance s along the route. */
    fun sample(s: Double): Pair<XY, XY> {
        val d = s.coerceIn(0.0, lengthM)
        var i = 0
        while (i < points.size - 2 && cumulative[i + 1] < d) i++
        val seg = cumulative[i + 1] - cumulative[i]
        val t = if (seg < 1e-9) 0.0 else (d - cumulative[i]) / seg
        val a = points[i]
        val b = points[i + 1]
        return (a + (b - a) * t) to normalize(b.x - a.x, b.y - a.y)
    }

    /** Chevron placements (position, heading) from just ahead of [alongM] to [chevronAheadM]. */
    fun chevrons(alongM: Double): List<Pair<XY, XY>> {
        val out = ArrayList<Pair<XY, XY>>()
        // Snap to a fixed 0.5 m lattice along the route so chevrons do not swim as you walk.
        var s = (((alongM + 0.6) / chevronStepM).roundToInt()) * chevronStepM
        while (s < minOf(lengthM, alongM + chevronAheadM)) {
            out.add(sample(s))
            s += chevronStepM
        }
        return out
    }

    fun instruction(p: Progress): String = when {
        p.arrived -> "You have arrived"
        p.offRoute -> "Off route – recalculating"
        p.nextTurn == "arrive" -> "Destination in %.0f m".format(p.remainingM)
        p.nextTurnInM < 1.5 -> "Turn ${p.nextTurn} now"
        else -> "In %.0f m, turn %s".format(p.nextTurnInM, p.nextTurn)
    }
}
