package edu.team2.acousticbench

import android.app.Activity
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.Choreographer
import android.view.Gravity
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.LockSupport
import kotlin.concurrent.thread
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.sqrt

/**
 * 온디바이스 측정 앱 (팀 2 음향인식). adb 로 실행한다.
 *
 * ① 창당 추론 지연 · 피크 메모리
 *   adb shell am start -n edu.team2.acousticbench/.MainActivity --es mode bench --es variant B
 *   입력 : files/bench_windows.f32 (시험셋 창 510개, PC 측정과 같은 창)
 *   절차 : 워밍업 10회 → 100회 × 5세트, 창 1개 → 비명 확률(전처리 · YAMNet · 2창 평균 · head), CPU 4 스레드 · 배치 1
 *   메모리 : 모델 적재 전 VmRSS(기준)와 측정 종료 시 VmHWM(프로세스 최대 상주 메모리)
 *
 * ② 알림 지연 t2 − t0
 *   adb shell am start -n edu.team2.acousticbench/.MainActivity --es mode alarm --es variant B [--ei reps 2] [--ei limit 10]
 *   입력 : files/clips/ (시험 비명 500개의 비명 구간 클립) + files/labels.csv
 *   절차 : 클립 앞 3초 무음, 실시간 속도(0.4875초마다 소리 구간 1개)로 입력, 클립별 첫 경보를 측정값으로 사용
 *   t0 = 판정을 확정 지은 마지막 소리 구간의 입력 시작, ti = 그 구간 입력 완료, t1 = 판정 완료, t2 = 경보 화면이 그려진 시각
 *
 * ③ 기기 정확도
 *   adb shell am start -n edu.team2.acousticbench/.MainActivity --es mode eval --es variant C2
 *   입력 : files/eval/ (시험셋 750개 원본 길이) + files/eval_labels.csv → 창별 비명 확률 CSV, 감지 · 오경보 집계는 PC(16_a23_accuracy.py)
 *
 * ④ 정상 스트림(FA/h)
 *   adb shell am start -n edu.team2.acousticbench/.MainActivity --es mode stream --es variant C2
 *   입력 : files/fah/ (1시간 정상 스트림) + files/fah_labels.csv → 창별 비명 확률 CSV, 오경보 횟수 집계는 PC(18_fah.py)
 *   1시간 wav는 힙 한도를 넘으므로 파일을 메모리 매핑해 창 단위로 읽는다. 스트림 하나를 처음부터 끝까지 이어서 판정한다.
 *
 * 결과 : files/results/ 에 JSON · CSV 저장, 끝나면 <mode>_<variant>.done 표식 파일을 남긴다.
 */
class MainActivity : Activity() {

    companion object {
        const val TAG = "ACOUSTIC_BENCH"
        const val SR = 16000
        const val HOP = 7800
        const val WINDOW = Pipeline.WINDOW
        const val SILENCE_SEC = 3.0
        const val POOL = 2
        const val THR = 0.85f
        const val K = 3
    }

    private val ui = Handler(Looper.getMainLooper())
    private lateinit var status: TextView
    private lateinit var info: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val mode = intent.getStringExtra("mode") ?: "idle"
        val variant = intent.getStringExtra("variant") ?: "B"
        val headFile = intent.getStringExtra("head") ?: Pipeline.HEAD      // eval · stream 모드 : 다른 head 선택(예 head_v2_fp32.tflite)
        val tag = intent.getStringExtra("tag") ?: variant                   // 결과 파일 · 완료 표식 이름(예 Bh2)
        buildUi(mode, tag)
        val baseRss = procStatus("VmRSS")
        when (mode) {
            "bench" -> thread(name = "bench", priority = Thread.MAX_PRIORITY) { guard { runBench(variant, baseRss) } }
            "alarm" -> thread(name = "alarm", priority = Thread.MAX_PRIORITY) {
                guard { runAlarm(variant, intent.getIntExtra("reps", 2), intent.getIntExtra("limit", 0), baseRss) }
            }
            "eval" -> thread(name = "eval", priority = Thread.MAX_PRIORITY) { guard { runEval(variant, headFile, tag) } }
            "stream" -> thread(name = "stream", priority = Thread.MAX_PRIORITY) { guard { runStream(variant, headFile, tag) } }
            else -> info.text = "adb 로 mode(bench|alarm) 와 variant(${Pipeline.VARIANTS.keys.joinToString("|")}) 를 지정해 실행하세요."
        }
    }

    private fun guard(block: () -> Unit) = try {
        block()
    } catch (t: Throwable) {
        Log.e(TAG, "FAILED", t)
        show("오류 : ${t.message}")
        File(resultsDir(), "error.txt").writeText(Log.getStackTraceString(t))
    }

    private fun buildUi(mode: String, variant: String) {
        val dp = resources.displayMetrics.density
        fun tv(size: Float, bold: Boolean = false) = TextView(this).apply {
            textSize = size; setTextColor(Color.rgb(230, 232, 236)); if (bold) typeface = Typeface.DEFAULT_BOLD
            setPadding((16 * dp).toInt(), (8 * dp).toInt(), (16 * dp).toInt(), (8 * dp).toInt())
        }
        val title = tv(19f, true).apply {
            text = when (mode) {
                "bench" -> "창당 추론 지연 · 메모리 — $variant"
                "alarm" -> "알림 지연 (t2 − t0) — $variant"
                "eval" -> "기기 정확도 (시험셋 750) — $variant"
                "stream" -> "정상 스트림 오경보 (FA/h) — $variant"
                else -> "음향인식 측정"
            }
        }
        val rule = tv(13f).apply {
            text = "판정 규칙 : 2창 평균 · 임계값 $THR · 연속 ${K}창 / CPU 4 스레드 · 배치 1 · XNNPACK"
            setTextColor(Color.rgb(154, 163, 178))
        }
        status = tv(34f, true).apply {
            gravity = Gravity.CENTER; setBackgroundColor(Color.DKGRAY); text = "대기"
            setPadding(0, (28 * dp).toInt(), 0, (28 * dp).toInt())
        }
        info = tv(15f)
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setBackgroundColor(Color.rgb(15, 17, 21))
            addView(title); addView(rule); addView(status); addView(info)
        }
        setContentView(ScrollView(this).apply { setBackgroundColor(Color.rgb(15, 17, 21)); addView(col) })
    }

    private fun show(msg: String) = ui.post { info.text = msg }
    private fun resultsDir() = File(getExternalFilesDir(null), "results").apply { mkdirs() }
    private fun stamp() = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    /** /proc/self/status 의 kB 값 → MB. */
    private fun procStatus(key: String): Double =
        File("/proc/self/status").readLines().firstOrNull { it.startsWith("$key:") }
            ?.replace(Regex("[^0-9]"), "")?.toDoubleOrNull()?.div(1024.0) ?: Double.NaN

    /** numpy.percentile(linear) 와 같은 방식. */
    private fun percentile(sorted: List<Double>, q: Double): Double {
        if (sorted.isEmpty()) return Double.NaN
        val pos = q * (sorted.size - 1)
        val lo = floor(pos).toInt(); val hi = ceil(pos).toInt()
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
    }

    private fun deviceInfo() = JSONObject().apply {
        put("model", Build.MODEL); put("device", Build.DEVICE); put("android", Build.VERSION.RELEASE)
        put("sdk", Build.VERSION.SDK_INT); put("soc", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "")
        put("tflite", "org.tensorflow:tensorflow-lite:2.17.0 (XNNPACK)")
    }

    // ───────────────────────── ① 창당 추론 지연 ─────────────────────────
    private fun runBench(variant: String, baseRss: Double) {
        val f = File(getExternalFilesDir(null), "bench_windows.f32")
        val n = (f.length() / 4 / WINDOW).toInt()
        require(n >= 510) { "bench_windows.f32 창 수 부족 : $n" }
        val wins = RandomAccessFile(f, "r").use { raf ->
            val fb = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, f.length()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            Array(510) { i -> FloatArray(WINDOW).also { fb.position(i * WINDOW); fb.get(it) } }
        }
        show("모델 적재 중…")
        val tl = System.nanoTime()
        val pipe = Pipeline(this, variant)
        val loadMs = (System.nanoTime() - tl) / 1e6
        val rssLoaded = procStatus("VmRSS")
        val det = Detector(pipe, POOL, THR, K)
        val probs = DoubleArray(510)

        for (i in 0 until 10) probs[i] = det.process(wins[i]).prob.toDouble()
        val sets = ArrayList<List<Double>>()
        for (k in 0 until 5) {
            val ts = ArrayList<Double>(100)
            for (i in 10 + k * 100 until 10 + (k + 1) * 100) {
                val t = System.nanoTime()
                val r = det.process(wins[i])
                ts += (System.nanoTime() - t) / 1e6
                probs[i] = r.prob.toDouble()
            }
            sets += ts
            show("세트 ${k + 1} / 5 : 평균 ${"%.2f".format(ts.average())} ms")
        }
        val all = sets.flatten().sorted()
        val hwm = procStatus("VmHWM")
        val out = JSONObject().apply {
            put("variant", variant); put("files", JSONArray(pipe.files + Pipeline.HEAD)); put("model_mb", pipe.modelBytes / 1e6)
            put("n", all.size); put("mean_ms", all.average()); put("p50_ms", percentile(all, 0.5)); put("p95_ms", percentile(all, 0.95))
            put("max_ms", all.last()); put("min_ms", all.first())
            put("set_means", JSONArray(sets.map { it.average() })); put("set_p95", JSONArray(sets.map { percentile(it.sorted(), 0.95) }))
            put("times_ms", JSONArray(sets.flatten()))
            put("load_ms", loadMs); put("rss_base_mb", baseRss); put("rss_after_load_mb", rssLoaded)
            put("vmhwm_mb", hwm); put("vmrss_end_mb", procStatus("VmRSS"))
            put("probs", JSONArray(probs.toList()))
            put("rule", "pool $POOL · thr $THR · K $K"); put("threads", 4); put("device", deviceInfo()); put("stamp", stamp())
        }
        val name = "bench_${variant}_${stamp()}.json"
        File(resultsDir(), name).writeText(out.toString(1))
        File(resultsDir(), "bench_$variant.done").writeText(name)
        pipe.close()
        val msg = "BENCH_DONE variant=$variant mean=${"%.2f".format(all.average())} p95=${"%.2f".format(percentile(all, 0.95))} " +
                "max=${"%.2f".format(all.last())} hwm=${"%.1f".format(hwm)}MB base=${"%.1f".format(baseRss)}MB load=${"%.0f".format(loadMs)}ms"
        Log.i(TAG, msg)
        ui.post {
            status.text = "측정 완료"; status.setBackgroundColor(Color.rgb(46, 158, 91))
            info.text = "창당 지연 평균 ${"%.2f".format(all.average())} ms · p95 ${"%.2f".format(percentile(all, 0.95))} ms · 최대 ${"%.2f".format(all.last())} ms\n" +
                    "세트별 평균 ${sets.joinToString(" / ") { "%.2f".format(it.average()) }} ms\n" +
                    "피크 RSS(VmHWM) ${"%.1f".format(hwm)} MB · 모델 적재 전 ${"%.1f".format(baseRss)} MB · 모델 ${"%.1f".format(pipe.modelBytes / 1e6)} MB\n결과 : $name"
        }
    }

    // ───────────────────────── ③ 기기 정확도 ─────────────────────────
    /**
     * 시험셋 750개(files/eval/ + eval_labels.csv)를 실시간 대기 없이 판정 경로에 넣고 창별 비명 확률을 저장한다.
     * 창 시작 0, 0.4875, … 초(PC 평가와 같음), 파일마다 2창 평균을 새로 시작. 감지 · 오경보 집계는 PC에서 같은 규칙으로 한다.
     */
    private fun runEval(variant: String, headFile: String = Pipeline.HEAD, tag: String = variant) {
        val root = getExternalFilesDir(null)!!
        val files = File(root, "eval_labels.csv").readLines().drop(1).filter { it.isNotBlank() }.map { it.substringBefore(',') }
        val pipe = Pipeline(this, variant, headFile = headFile)
        val det = Detector(pipe, POOL, THR, K)
        val out = StringBuilder("file,n_windows,probs\n")
        val t0 = System.nanoTime(); var nWin = 0
        for ((i, name) in files.withIndex()) {
            val y = readWav(File(root, "eval/$name"))
            det.reset()
            val probs = ArrayList<String>()
            var s = 0
            while (s + WINDOW <= y.size) {
                probs += "%.6f".format(Locale.US, det.process(y.copyOfRange(s, s + WINDOW)).prob)
                s += HOP
            }
            nWin += probs.size
            out.append(name).append(',').append(probs.size).append(',').append(probs.joinToString(";")).append('\n')
            if ((i + 1) % 25 == 0) show("파일 ${i + 1} / ${files.size} · 창 $nWin 개 · 경과 ${"%.0f".format((System.nanoTime() - t0) / 1e9)}초")
        }
        val name = "eval_${tag}_${stamp()}.csv"
        File(resultsDir(), name).writeText(out.toString())
        File(resultsDir(), "eval_$tag.done").writeText(name)
        pipe.close()
        val sec = (System.nanoTime() - t0) / 1e9
        Log.i(TAG, "EVAL_DONE variant=$variant head=$headFile files=${files.size} windows=$nWin sec=${"%.0f".format(sec)}")
        ui.post {
            status.text = "측정 완료"; status.setBackgroundColor(Color.rgb(46, 158, 91))
            info.text = "파일 ${files.size}개 · 창 $nWin 개 · ${"%.0f".format(sec)}초\n결과 : $name (감지 · 오경보 집계는 PC에서)"
        }
    }

    // ───────────────────────── ④ 정상 스트림(FA/h) ─────────────────────────
    /**
     * files/fah/ 의 1시간 스트림을 실시간 대기 없이 판정 경로에 넣고 창별 비명 확률을 저장한다.
     * 창 시작 0, 0.4875, … 초, 스트림마다 2창 평균을 새로 시작(스트림 안에서는 끊지 않음). 오경보 횟수 집계는 PC에서 한다.
     */
    private fun runStream(variant: String, headFile: String = Pipeline.HEAD, tag: String = variant) {
        val root = getExternalFilesDir(null)!!
        val files = File(root, "fah_labels.csv").readLines().drop(1).filter { it.isNotBlank() }.map { it.substringBefore(',') }
        val pipe = Pipeline(this, variant, headFile = headFile)
        val det = Detector(pipe, POOL, THR, K)
        val out = StringBuilder("file,n_windows,probs\n")
        val t0 = System.nanoTime(); var nWin = 0
        val window = FloatArray(WINDOW)
        for (name in files) {
            val pcm = mapWav(File(root, "fah/$name"))
            val n = pcm.remaining()
            det.reset()
            val probs = StringBuilder()
            var s = 0; var k = 0; var alarms = 0
            while (s + WINDOW <= n) {
                for (j in 0 until WINDOW) window[j] = pcm.get(s + j) / 32768f
                val r = det.process(window)
                if (k > 0) probs.append(';')
                probs.append("%.6f".format(Locale.US, r.prob))
                if (r.alarm) alarms++
                s += HOP; k++
                if (k % 500 == 0) show("$name : 창 $k 개 · 경보 창 $alarms 개 · 경과 ${"%.0f".format((System.nanoTime() - t0) / 1e9)}초")
            }
            nWin += k
            out.append(name).append(',').append(k).append(',').append(probs).append('\n')
        }
        val name = "stream_${tag}_${stamp()}.csv"
        File(resultsDir(), name).writeText(out.toString())
        File(resultsDir(), "stream_$tag.done").writeText(name)
        pipe.close()
        val sec = (System.nanoTime() - t0) / 1e9
        Log.i(TAG, "STREAM_DONE variant=$variant head=$headFile files=${files.size} windows=$nWin sec=${"%.0f".format(sec)}")
        ui.post {
            status.text = "측정 완료"; status.setBackgroundColor(Color.rgb(46, 158, 91))
            info.text = "스트림 ${files.size}개 · 창 $nWin 개 · ${"%.0f".format(sec)}초\n결과 : $name (오경보 집계는 PC에서)"
        }
    }

    /** 16 kHz · 모노 · 16비트 wav 의 data 청크를 메모리 매핑해 ShortBuffer 로 돌려준다(파일 전체를 힙에 올리지 않음). */
    private fun mapWav(f: File): java.nio.ShortBuffer {
      RandomAccessFile(f, "r").use { raf ->
        val ch = raf.channel
        val hdr = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        val riff = ByteBuffer.allocate(12); ch.read(riff, 0)
        require(String(riff.array(), 0, 4) == "RIFF" && String(riff.array(), 8, 4) == "WAVE") { "wav 아님: ${f.name}" }
        var p = 12L; var fmt = 0; var chn = 0; var rate = 0; var bits = 0
        while (p + 8 <= ch.size()) {
            hdr.clear(); ch.read(hdr, p); hdr.flip()
            val id = String(ByteArray(4).also { hdr.get(it) }); val len = hdr.int.toLong() and 0xffffffffL
            if (id == "fmt ") {
                val b = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN); ch.read(b, p + 8); b.flip()
                fmt = b.short.toInt(); chn = b.short.toInt(); rate = b.int; b.int; b.short; bits = b.short.toInt()
            }
            if (id == "data") {
                require(fmt == 1 && chn == 1 && rate == SR && bits == 16) { "규격 부적합: ${f.name}" }
                val size = minOf(len, ch.size() - p - 8)
                return ch.map(FileChannel.MapMode.READ_ONLY, p + 8, size).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
            }
            p += 8 + len + (len and 1L)
        }
        error("data 청크 없음: ${f.name}")
      }
    }

    // ───────────────────────── ② 알림 지연 ─────────────────────────
    data class Clip(val file: String, val stage: String, val gender: String)

    private fun readWav(f: File): FloatArray {
        val b = f.readBytes()
        val bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
        require(String(b, 0, 4) == "RIFF" && String(b, 8, 4) == "WAVE") { "wav 아님: ${f.name}" }
        var p = 12; var fmt = 0; var ch = 0; var rate = 0; var bits = 0
        while (p + 8 <= b.size) {
            val id = String(b, p, 4); val len = bb.getInt(p + 4)
            if (id == "fmt ") { fmt = bb.getShort(p + 8).toInt(); ch = bb.getShort(p + 10).toInt(); rate = bb.getInt(p + 12); bits = bb.getShort(p + 22).toInt() }
            if (id == "data") {
                require(fmt == 1 && ch == 1 && rate == SR && bits == 16) { "규격 부적합: ${f.name}" }
                val n = minOf(len, b.size - p - 8) / 2
                return FloatArray(n) { bb.getShort(p + 8 + it * 2) / 32768f }
            }
            p += 8 + len + (len and 1)
        }
        error("data 청크 없음: ${f.name}")
    }

    private fun runAlarm(variant: String, reps: Int, limit: Int, baseRss: Double) {
        val root = getExternalFilesDir(null)!!
        val clips = File(root, "labels.csv").readLines().drop(1).filter { it.isNotBlank() }.map {
            val c = it.split(',', limit = 5); Clip(c[0].trim(), c[1].trim(), c[2].trim())
        }
        var trials = (0 until reps).flatMap { clips }
        if (limit > 0) trials = trials.take(limit)

        val pipe = Pipeline(this, variant)
        val det = Detector(pipe, POOL, THR, K)
        val window = FloatArray(WINDOW)
        val hopNs = HOP * 1_000_000_000L / SR
        val base = System.nanoTime()
        var next = base + hopNs
        var lastTi = base

        /** 실제 마이크처럼 소리 구간 하나가 다 찰 때까지 기다렸다가 창을 밀어 넣는다. @return (t0, ti) */
        fun feedHop(src: FloatArray, off: Int): Pair<Long, Long> {
            while (true) { val d = next - System.nanoTime(); if (d <= 0) break; LockSupport.parkNanos(d) }
            next += hopNs
            System.arraycopy(window, HOP, window, 0, WINDOW - HOP)
            for (i in 0 until HOP) window[WINDOW - HOP + i] = if (off + i < src.size) src[off + i] else 0f
            val ti = System.nanoTime()
            val t0 = lastTi; lastTi = ti
            return Pair(t0, ti)
        }

        val header = "trial,clip,stage,gender,t0_ms,ti_ms,t1_ms,t2_ms,accum_ms,decide_ms,alarm_latency_ms,after_input_ms,prob,result"
        val csv = StringBuilder(header).append('\n')
        val lat = ArrayList<Double>(); val acc = ArrayList<Double>(); val dec = ArrayList<Double>(); val aft = ArrayList<Double>()
        var miss = 0; var unmeasured = 0
        val silence = FloatArray((SILENCE_SEC * SR).toInt())
        val f1 = { v: Double -> "%.2f".format(v) }
        Log.i(TAG, "ALARM_START variant=$variant trials=${trials.size}")

        for ((idx, c) in trials.withIndex()) {
            val clip = readWav(File(root, "clips/${c.file}"))
            next = System.nanoTime() + hopNs          // 파일 읽기 시간만큼 입력 시계를 다시 맞춘다
            lastTi = System.nanoTime()
            det.reset()
            ui.post { status.text = "대기"; status.setBackgroundColor(Color.DKGRAY) }
            var off = 0
            while (off < silence.size) { feedHop(silence, off); det.process(window.copyOf()); off += HOP }
            var got = false; off = 0
            val trial = idx + 1
            while (off < clip.size && !got) {
                val (t0, ti) = feedHop(clip, off); off += HOP
                val r = det.process(window.copyOf())
                val t1 = System.nanoTime()
                if (!r.alarm) continue
                got = true
                val latch = CountDownLatch(1); var t2 = 0L
                ui.post {
                    status.text = "비명 감지!"; status.setBackgroundColor(Color.RED)
                    // 경보 화면이 실제로 그려진 프레임 직후 시각
                    Choreographer.getInstance().postFrameCallback { status.post { t2 = System.nanoTime(); latch.countDown() } }
                }
                if (!latch.await(5, TimeUnit.SECONDS)) {
                    unmeasured++
                    csv.append("$trial,${c.file},${c.stage},${c.gender},,,,,,,,,,unmeasured\n")
                    break
                }
                val ms = { t: Long -> (t - base) / 1e6 }
                val l = (t2 - t0) / 1e6
                lat += l; acc += (ti - t0) / 1e6; dec += (t1 - ti) / 1e6; aft += (t2 - ti) / 1e6
                csv.append("$trial,${c.file},${c.stage},${c.gender},${f1(ms(t0))},${f1(ms(ti))},${f1(ms(t1))},${f1(ms(t2))}," +
                        "${f1((ti - t0) / 1e6)},${f1((t1 - ti) / 1e6)},${f1(l)},${f1((t2 - ti) / 1e6)},${"%.4f".format(r.prob)},detected\n")
            }
            if (!got) {
                miss++
                csv.append("$trial,${c.file},${c.stage},${c.gender},,,,,,,,,,missed\n")
            }
            if (trial % 50 == 0) Log.i(TAG, "ALARM_PROGRESS $trial/${trials.size} measured=${lat.size} miss=$miss mean=${if (lat.isEmpty()) "-" else f1(lat.average())}")
            show("시행 $trial / ${trials.size}\n이번 알림 지연 ${if (got && lat.isNotEmpty()) f1(lat.last()) else "-"} ms\n" +
                    "누적 평균 ${if (lat.isEmpty()) "-" else f1(lat.average())} ms · 최댓값 ${lat.maxOrNull()?.let(f1) ?: "-"} ms\n미감지 $miss 건" +
                    if (unmeasured > 0) " · 미측정 $unmeasured 건" else "")
        }

        val s = lat.sorted()
        val mean = if (s.isEmpty()) Double.NaN else s.average()
        val sd = if (s.isEmpty()) Double.NaN else sqrt(s.sumOf { (it - mean) * (it - mean) } / s.size)
        val hwm = procStatus("VmHWM")
        val summary = JSONObject().apply {
            put("variant", variant); put("trials", trials.size); put("measured", s.size); put("missed", miss); put("unmeasured", unmeasured)
            put("mean_ms", mean); put("sd_ms", sd); put("p50_ms", percentile(s, 0.5)); put("p95_ms", percentile(s, 0.95))
            put("max_ms", s.lastOrNull() ?: Double.NaN); put("min_ms", s.firstOrNull() ?: Double.NaN); put("over_800", s.count { it > 800 })
            put("accum_mean_ms", acc.average()); put("decide_mean_ms", dec.average()); put("decide_p95_ms", percentile(dec.sorted(), 0.95))
            put("after_input_mean_ms", aft.average())
            put("rss_base_mb", baseRss); put("vmhwm_mb", hwm)
            put("rule", "pool $POOL · thr $THR · K $K"); put("silence_s", SILENCE_SEC); put("reps", reps); put("device", deviceInfo()); put("stamp", stamp())
        }
        val st = stamp()
        File(resultsDir(), "alarm_${variant}_$st.csv").writeText(csv.toString())
        File(resultsDir(), "alarm_${variant}_$st.json").writeText(summary.toString(1))
        File(resultsDir(), "alarm_$variant.done").writeText("alarm_${variant}_$st")
        pipe.close()
        Log.i(TAG, "ALARM_DONE variant=$variant measured=${s.size} miss=$miss unmeasured=$unmeasured mean=${f1(mean)} sd=${f1(sd)} " +
                "p95=${f1(percentile(s, 0.95))} max=${s.lastOrNull()?.let(f1)} hwm=${"%.1f".format(hwm)}MB")
        ui.post {
            status.text = "측정 완료"; status.setBackgroundColor(Color.rgb(46, 158, 91))
            info.text = "시행 ${trials.size} · 측정 ${s.size} · 미감지 $miss" + (if (unmeasured > 0) " · 미측정 $unmeasured" else "") +
                    "\n알림 지연 평균 ${f1(mean)} ms · 표준편차 ${f1(sd)} · p95 ${f1(percentile(s, 0.95))} · 최댓값 ${s.lastOrNull()?.let(f1)} ms" +
                    "\n피크 RSS(VmHWM) ${"%.1f".format(hwm)} MB"
        }
    }
}
