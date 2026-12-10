package edu.team2.acousticbench

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.RectF
import android.view.View

/**
 * 실시간 데모(live 모드)용 최근 비명 확률 그래프. 창 1개(0.4875초)마다 막대 1개, 최근 [cap]개.
 * 막대 색 : 기준값 미만 = 파랑, 기준값 이상 = 주황, 경보(연속 K창) = 빨강. 점선 = 기준값.
 */
class ProbGraph(ctx: Context, private val thr: Float, private val cap: Int = 60) : View(ctx) {
    private val vals = ArrayDeque<Float>()
    private val kinds = ArrayDeque<Int>()                     // 0 미만 · 1 이상 · 2 경보
    private val dp = ctx.resources.displayMetrics.density
    private val bg = Paint().apply { color = Color.rgb(24, 27, 33) }
    private val grid = Paint().apply { color = Color.rgb(48, 53, 63); strokeWidth = 1 * dp }
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(232, 89, 12); strokeWidth = 2 * dp; pathEffect = DashPathEffect(floatArrayOf(8 * dp, 6 * dp), 0f)
    }
    private val bar = Paint(Paint.ANTI_ALIAS_FLAG)
    private val txt = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(154, 163, 178); textSize = 12 * dp }
    private val cols = intArrayOf(Color.rgb(91, 141, 239), Color.rgb(232, 140, 40), Color.rgb(224, 49, 49))

    fun push(p: Float, kind: Int) {
        synchronized(vals) {
            vals.addLast(p); kinds.addLast(kind)
            while (vals.size > cap) { vals.removeFirst(); kinds.removeFirst() }
        }
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val w = width.toFloat(); val h = height.toFloat()
        val l = 40 * dp; val r = w - 12 * dp; val t = 14 * dp; val b = h - 26 * dp
        c.drawRect(0f, 0f, w, h, bg)
        val y = { v: Float -> b - (b - t) * v }
        for (v in floatArrayOf(0f, 0.5f, 1f)) {
            c.drawLine(l, y(v), r, y(v), grid)
            c.drawText("%.1f".format(v), 8 * dp, y(v) + 4 * dp, txt)
        }
        val slot = (r - l) / cap
        synchronized(vals) {
            val off = cap - vals.size
            vals.forEachIndexed { i, v ->
                bar.color = cols[kinds[i]]
                val x0 = l + (off + i) * slot + slot * 0.15f
                c.drawRoundRect(RectF(x0, y(v.coerceIn(0f, 1f)), x0 + slot * 0.7f, b), 2 * dp, 2 * dp, bar)
            }
        }
        c.drawLine(l, y(thr), r, y(thr), line)
        c.drawText("기준 $thr", l + 6 * dp, y(thr) - 6 * dp, txt.apply { color = Color.rgb(232, 140, 40) })
        txt.color = Color.rgb(154, 163, 178)
        c.drawText("최근 ${"%.0f".format(cap * 0.4875)}초 · 0.49초마다 판정", l, h - 8 * dp, txt)
    }
}
