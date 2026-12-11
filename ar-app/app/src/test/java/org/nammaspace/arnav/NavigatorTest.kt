package org.nammaspace.arnav

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NavigatorTest {
    // An L-shaped route: 4 m east, then 3 m north (a left turn).
    private val route = Navigator(listOf(XY(0.0, 0.0), XY(4.0, 0.0), XY(4.0, 3.0)))

    @Test fun lengthAndProgress() {
        assertEquals(7.0, route.lengthM, 1e-9)
        val p = route.progress(XY(1.0, 0.2))
        assertEquals(1.0, p.alongM, 1e-9)
        assertEquals(0.2, p.offsetM, 1e-9)
        assertEquals(6.0, p.remainingM, 1e-9)
        assertEquals("left", p.nextTurn)
        assertEquals(3.0, p.nextTurnInM, 1e-9)
        assertFalse(p.offRoute)
    }

    @Test fun offRouteAndArrival() {
        assertTrue(route.progress(XY(2.0, 2.5)).offRoute)
        assertTrue(route.progress(XY(4.0, 2.6)).arrived)
    }

    @Test fun chevronsFollowTheRouteOnAFixedLattice() {
        val a = route.chevrons(1.0)
        val b = route.chevrons(1.1)
        assertEquals(a.first().first, b.first().first)          // no swimming between nearby positions
        val (p, dir) = a.first { it.first.x > 3.9 && it.first.y > 0.4 }
        assertEquals(4.0, p.x, 1e-9)
        assertEquals(1.0, dir.y, 1e-9)                            // heading north after the turn
        assertTrue(a.all { it.first.x <= 4.0 + 1e-9 && it.first.y >= -1e-9 })
    }

    @Test fun projectionPutsPrincipalPointWhereTheImageShowsIt() {
        // 640×360 image (landscape) shown centre-cropped on a 1080×1920 portrait view.
        val p = Mat4.projectionForImage(500f, 500f, 320f, 180f, 640, 360, 1080, 1920)
        // A point straight ahead (GL camera looks down -z) lands at the image centre → NDC 0, 0.
        val x = p[0] * 0f + p[8] * -2f + p[12]
        val y = p[5] * 0f + p[9] * -2f + p[13]
        val w = p[11] * -2f
        assertEquals(0f, x / w, 1e-5f)
        assertEquals(0f, y / w, 1e-5f)
    }
}
