package edu.team2.screamrec

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.app.AlertDialog
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaPlayer
import android.media.MediaRecorder
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputFilter
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.concurrent.thread
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.max

/**
 * 비명 직접 녹음 앱 (팀 2 음향인식).
 *
 * 저장 형식 : WAV · 16 kHz · 모노 · 16비트 PCM (학습 · 개발 · 시험 데이터, 측정 앱 입력과 같은 형식)
 * 저장 위치 : files/recordings/scream_<M|F>_<번호>_<화자>_<날짜_시각>.wav  +  recordings.csv (녹음 정보)
 *   번호는 성별마다 계속 늘어나는 번호(지운 번호는 다시 쓰지 않음) → PC에서 비명_남자 (번호).wav 로 정리(24_pull_recordings.py)
 * 입력 : 가공 없는 입력(UNPROCESSED)을 지원하면 그것을, 아니면 VOICE_RECOGNITION(자동 이득 · 잡음 제거 없음)을 쓴다.
 * 앱이 화면에서 벗어나면 녹음을 멈추고 저장한다(백그라운드 마이크 제한).
 */
class MainActivity : Activity() {

    companion object {
        const val SR = 16000
        const val MIN_SEC = 0.3
        const val MAX_SEC = 300.0
        const val GOAL_CLIPS = 50
        const val GOAL_SPEAKERS = 5
        const val CSV_HEADER = "file,gender,number,speaker,duration_s,peak_dbfs,clipped_samples,audio_source,recorded_at,device"
        val NAME = Regex("""scream_([MF])_(\d+)_([A-Z0-9]+)_(\d{8}_\d{6})\.wav""")
    }

    data class Rec(val file: File, val gender: String, val num: Int, val speaker: String, val stamp: String) {
        val sec: Double get() = max(0L, file.length() - 44) / 2.0 / SR
        val label: String get() = "비명_${if (gender == "M") "남자" else "여자"} ($num)"
    }

    private val ui = Handler(Looper.getMainLooper())
    private lateinit var dir: File
    private lateinit var prefs: SharedPreferences
    private var source = MediaRecorder.AudioSource.VOICE_RECOGNITION
    private var sourceName = "VOICE_RECOGNITION"

    @Volatile private var recording = false
    private var player: MediaPlayer? = null
    private var playing: File? = null
    private var recs: List<Rec> = emptyList()

    private lateinit var speakerEdit: EditText
    private lateinit var genderGroup: RadioGroup
    private lateinit var maleBtn: RadioButton
    private lateinit var femaleBtn: RadioButton
    private lateinit var recBtn: Button
    private lateinit var statusText: TextView
    private lateinit var levelBar: ProgressBar
    private lateinit var countText: TextView
    private lateinit var listBox: LinearLayout

    private val bg = Color.rgb(15, 17, 21)
    private val card = Color.rgb(30, 33, 40)
    private val fg = Color.rgb(230, 232, 236)
    private val sub = Color.rgb(154, 163, 178)
    private val red = Color.rgb(216, 67, 67)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        dir = File(getExternalFilesDir(null), "recordings").apply { mkdirs() }
        prefs = getSharedPreferences("rec", MODE_PRIVATE)
        val am = getSystemService(AudioManager::class.java)
        if (am?.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED) == "true") {
            source = MediaRecorder.AudioSource.UNPROCESSED; sourceName = "UNPROCESSED"
        }
        buildUi()
        repairHeaders()
        refresh()
    }

    override fun onPause() {
        super.onPause()
        if (recording) stopRecording()
        stopPlayback()
        prefs.edit().putString("speaker", speakerEdit.text.toString()).apply()
    }

    override fun onDestroy() {
        super.onDestroy()
        player?.release(); player = null
    }

    // ───────────────────────── 화면 ─────────────────────────
    private fun px(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun tv(size: Float, color: Int = fg, bold: Boolean = false) = TextView(this).apply {
        textSize = size; setTextColor(color); if (bold) typeface = Typeface.DEFAULT_BOLD
    }

    private fun btn(text: String, color: Int) = Button(this).apply {
        this.text = text; setTextColor(Color.WHITE); setBackgroundColor(color); isAllCaps = false; textSize = 15f
    }

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setBackgroundColor(bg); setPadding(px(16), px(16), px(16), px(8))
        }
        root.addView(tv(22f, bold = true).apply { text = "비명 직접 녹음" })
        root.addView(tv(13f, sub).apply { text = "저장 형식 WAV · 16 kHz · 모노 · 16비트 · 입력 $sourceName"; setPadding(0, px(2), 0, px(12)) })

        val who = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        speakerEdit = EditText(this).apply {
            hint = "화자 ID (예 S01)"; setHintTextColor(sub); setTextColor(fg); setSingleLine()
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS
            filters = arrayOf<InputFilter>(InputFilter.LengthFilter(8))
            setText(prefs.getString("speaker", "S01"))
        }
        who.addView(tv(15f).apply { text = "화자 " })
        who.addView(speakerEdit, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        genderGroup = RadioGroup(this).apply { orientation = RadioGroup.HORIZONTAL }
        maleBtn = RadioButton(this).apply { id = View.generateViewId(); text = "남자"; setTextColor(fg); textSize = 15f }
        femaleBtn = RadioButton(this).apply { id = View.generateViewId(); text = "여자"; setTextColor(fg); textSize = 15f }
        val tint = ColorStateList(arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf()), intArrayOf(red, sub))
        maleBtn.buttonTintList = tint; femaleBtn.buttonTintList = tint            // 어두운 배경에서 선택 표시가 보이도록
        genderGroup.addView(maleBtn); genderGroup.addView(femaleBtn)
        when (prefs.getString("gender", "")) { "M" -> maleBtn.isChecked = true; "F" -> femaleBtn.isChecked = true }
        genderGroup.setOnCheckedChangeListener { _, _ -> prefs.edit().putString("gender", gender() ?: "").apply() }
        who.addView(genderGroup)
        root.addView(who)

        recBtn = btn("●  녹음 시작", red).apply { textSize = 22f; setOnClickListener { if (recording) stopRecording() else startRecording() } }
        root.addView(recBtn, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, px(84)).apply { topMargin = px(12) })
        statusText = tv(15f).apply { text = "대기"; gravity = Gravity.CENTER; setPadding(0, px(8), 0, px(4)) }
        root.addView(statusText)
        levelBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply { max = 100; progress = 0 }
        root.addView(levelBar, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, px(14)))

        countText = tv(16f, bold = true).apply { setPadding(0, px(14), 0, px(6)) }
        root.addView(countText)
        listBox = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        root.addView(ScrollView(this).apply { addView(listBox) }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        setContentView(root)
    }

    private fun gender(): String? = when (genderGroup.checkedRadioButtonId) { maleBtn.id -> "M"; femaleBtn.id -> "F"; else -> null }

    private fun speakerId(): String? = speakerEdit.text.toString().uppercase(Locale.US).filter { it in 'A'..'Z' || it in '0'..'9' }.ifEmpty { null }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private fun setControlsEnabled(on: Boolean) {
        speakerEdit.isEnabled = on; maleBtn.isEnabled = on; femaleBtn.isEnabled = on
        for (i in 0 until listBox.childCount) setTreeEnabled(listBox.getChildAt(i), on)
    }

    private fun setTreeEnabled(v: View, on: Boolean) {
        v.isEnabled = on
        if (v is LinearLayout) for (i in 0 until v.childCount) setTreeEnabled(v.getChildAt(i), on)
    }

    // ───────────────────────── 녹음 목록 · 정보 파일 ─────────────────────────
    private fun csvFile() = File(dir, "recordings.csv")

    private fun readCsv(): MutableMap<String, String> {
        val f = csvFile()
        if (!f.exists()) return mutableMapOf()
        return f.readLines().drop(1).filter { it.isNotBlank() }.associateBy { it.substringBefore(',') }.toMutableMap()
    }

    private fun writeCsv(m: Map<String, String>) = csvFile().writeText((listOf(CSV_HEADER) + m.values).joinToString("\n") + "\n")

    private fun load(): List<Rec> = (dir.listFiles() ?: emptyArray()).mapNotNull { f ->
        NAME.matchEntire(f.name)?.let { m -> Rec(f, m.groupValues[1], m.groupValues[2].toInt(), m.groupValues[3], m.groupValues[4]) }
    }.sortedWith(compareByDescending<Rec> { it.stamp }.thenByDescending { it.num })

    /** 녹음 중 앱이 강제 종료되면 WAV 머리말 길이가 0으로 남는다 → 실제 파일 길이로 고친다. */
    private fun repairHeaders() {
        for (r in load()) {
            val data = r.file.length() - 44
            if (data < 0) continue
            RandomAccessFile(r.file, "rw").use { raf ->
                raf.seek(40)
                val b = ByteArray(4); raf.readFully(b)
                val stored = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xffffffffL
                if (stored != data) { raf.seek(0); raf.write(wavHeader(data)) }
            }
        }
    }

    private fun refresh() {
        recs = load()
        val info = readCsv()
        val m = recs.count { it.gender == "M" }; val f = recs.size - m
        val spk = recs.map { it.speaker }.toSet().size
        val total = recs.sumOf { it.sec }
        countText.text = "녹음 ${recs.size}개 / 목표 $GOAL_CLIPS · 남 $m · 여 $f · 화자 ${spk}명 / 목표 $GOAL_SPEAKERS · " +
                "총 ${(total / 60).toInt()}분 ${"%.0f".format(total % 60)}초"
        listBox.removeAllViews()
        if (recs.isEmpty()) listBox.addView(tv(14f, sub).apply { text = "아직 녹음이 없습니다." })
        for (r in recs) listBox.addView(row(r, info[r.file.name]))
        setControlsEnabled(!recording)
    }

    private fun row(r: Rec, line: String?): View {
        val c = line?.split(',')
        val peak = c?.getOrNull(5)?.toDoubleOrNull(); val clipped = c?.getOrNull(6)?.toIntOrNull() ?: 0
        val t = "${r.stamp.substring(4, 6)}/${r.stamp.substring(6, 8)} ${r.stamp.substring(9, 11)}:${r.stamp.substring(11, 13)}:${r.stamp.substring(13, 15)}"
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; setBackgroundColor(card)
            setPadding(px(12), px(8), px(8), px(8))
        }
        val text = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        text.addView(tv(16f, bold = true).apply { this.text = "${r.label}  ·  ${r.speaker}" })
        text.addView(tv(13f, if (clipped > 0) Color.rgb(240, 160, 80) else sub).apply {
            this.text = "${"%.1f".format(r.sec)} s · $t" + (peak?.let { " · 최대 ${"%.1f".format(it)} dBFS" } ?: "") +
                    (if (clipped > 0) " · 클리핑 ${clipped}개" else "")
        })
        box.addView(text, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        val isPlaying = playing == r.file
        box.addView(btn(if (isPlaying) "■ 정지" else "▶ 재생", if (isPlaying) Color.rgb(46, 158, 91) else Color.rgb(60, 66, 80)).apply {
            setOnClickListener { togglePlay(r) }
        }, LinearLayout.LayoutParams(px(84), px(48)).apply { marginEnd = px(6) })
        box.addView(btn("삭제", Color.rgb(90, 40, 40)).apply { setOnClickListener { confirmDelete(r) } },
            LinearLayout.LayoutParams(px(64), px(48)))
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(0, 0, 0, px(6)); addView(box)
        }
    }

    // ───────────────────────── 재생 · 삭제 ─────────────────────────
    private fun togglePlay(r: Rec) {
        if (playing == r.file) { stopPlayback(); return }
        stopPlayback()
        try {
            player = MediaPlayer().apply {
                setDataSource(r.file.path)
                setOnCompletionListener { stopPlayback() }
                prepare(); start()
            }
            playing = r.file
        } catch (e: Exception) {
            toast("재생할 수 없습니다 : ${e.message}"); stopPlayback()
        }
        refresh()
    }

    private fun stopPlayback() {
        val was = playing != null
        player?.run { try { stop() } catch (_: Exception) {}; release() }
        player = null; playing = null
        if (was && ::listBox.isInitialized) refresh()
    }

    private fun confirmDelete(r: Rec) {
        AlertDialog.Builder(this)
            .setTitle("녹음 삭제")
            .setMessage("${r.label} (${r.speaker}, ${"%.1f".format(r.sec)} s)를 삭제할까요?\n삭제하면 되돌릴 수 없습니다.")
            .setPositiveButton("삭제") { _, _ ->
                if (playing == r.file) stopPlayback()
                val ok = r.file.delete()
                val m = readCsv(); m.remove(r.file.name); writeCsv(m)
                toast(if (ok) "${r.label} 삭제됨" else "삭제하지 못했습니다")
                statusText.text = if (ok) "${r.label} 삭제됨" else "삭제하지 못했습니다"
                refresh()
            }
            .setNegativeButton("취소", null)
            .show()
    }

    // ───────────────────────── 녹음 ─────────────────────────
    private fun nextNumber(g: String): Int = max(prefs.getInt("last_$g", 0), recs.filter { it.gender == g }.maxOfOrNull { it.num } ?: 0) + 1

    private fun wavHeader(dataBytes: Long): ByteArray = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
        put("RIFF".toByteArray()); putInt((36 + dataBytes).toInt()); put("WAVE".toByteArray())
        put("fmt ".toByteArray()); putInt(16); putShort(1); putShort(1); putInt(SR); putInt(SR * 2); putShort(2); putShort(16)
        put("data".toByteArray()); putInt(dataBytes.toInt())
    }.array()

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) toast("마이크 권한 허용됨 — 녹음 시작을 다시 누르세요")
        else toast("마이크 권한이 없으면 녹음할 수 없습니다")
    }

    @SuppressLint("MissingPermission")
    private fun startRecording() {
        val g = gender() ?: run { toast("성별(남자 · 여자)을 고르세요"); return }
        val spk = speakerId() ?: run { toast("화자 ID를 입력하세요 (영문 · 숫자)"); return }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1); return
        }
        stopPlayback()
        speakerEdit.setText(spk)
        prefs.edit().putString("speaker", spk).putString("gender", g).apply()
        val num = nextNumber(g)
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val file = File(dir, "scream_${g}_${"%03d".format(num)}_${spk}_$stamp.wav")
        val minBuf = AudioRecord.getMinBufferSize(SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val rec = try {
            AudioRecord(source, SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, max(minBuf, SR) * 2)
        } catch (e: Exception) { toast("마이크를 열 수 없습니다 : ${e.message}"); return }
        if (rec.state != AudioRecord.STATE_INITIALIZED) { rec.release(); toast("마이크를 열 수 없습니다"); return }

        recording = true
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        recBtn.text = "■  녹음 정지"; recBtn.setBackgroundColor(Color.rgb(46, 158, 91))
        statusText.text = "녹음 중 · ${if (g == "M") "남자" else "여자"} · $spk · 0.0 s"
        setControlsEnabled(false)
        thread(name = "rec", priority = Thread.MAX_PRIORITY) {
            var bytes = 0L; var peak = 0; var clipped = 0; var error: String? = null
            val buf = ShortArray(SR / 10)
            val bb = ByteBuffer.allocate(buf.size * 2).order(ByteOrder.LITTLE_ENDIAN)
            try {
                RandomAccessFile(file, "rw").use { raf ->
                    raf.setLength(0); raf.write(wavHeader(0))
                    rec.startRecording()
                    while (recording) {
                        val n = rec.read(buf, 0, buf.size)
                        if (n < 0) { error = "마이크 읽기 오류 ($n)"; break }
                        if (n == 0) continue
                        bb.clear(); var cp = 0
                        for (i in 0 until n) {
                            val s = buf[i].toInt(); val a = abs(s)
                            if (a > cp) cp = a
                            if (s >= 32767 || s <= -32768) clipped++
                            bb.putShort(buf[i])
                        }
                        raf.write(bb.array(), 0, n * 2); bytes += n * 2
                        if (cp > peak) peak = cp
                        val sec = bytes / 2.0 / SR
                        ui.post { showLevel(cp, sec, g, spk) }
                        if (sec >= MAX_SEC) recording = false
                    }
                    rec.stop()
                    raf.seek(0); raf.write(wavHeader(bytes))
                }
            } catch (e: Exception) {
                error = e.message
            } finally {
                rec.release()
            }
            ui.post { finishRecording(file, g, num, spk, stamp, bytes, peak, clipped, error) }
        }
    }

    private fun showLevel(chunkPeak: Int, sec: Double, g: String, spk: String) {
        val db = if (chunkPeak > 0) 20 * log10(chunkPeak / 32768.0) else -90.0
        levelBar.progress = ((db + 60) / 60 * 100).toInt().coerceIn(0, 100)
        statusText.text = "녹음 중 · ${if (g == "M") "남자" else "여자"} · $spk · ${"%.1f".format(sec)} s · ${"%.0f".format(db)} dBFS" +
                if (chunkPeak >= 32767) "  ⚠ 너무 큼(클리핑)" else ""
        statusText.setTextColor(if (chunkPeak >= 32767) Color.rgb(240, 160, 80) else fg)
    }

    private fun stopRecording() {
        recording = false
        recBtn.isEnabled = false
        statusText.text = "저장 중…"
    }

    private fun finishRecording(file: File, g: String, num: Int, spk: String, stamp: String, bytes: Long, peak: Int, clipped: Int, error: String?) {
        recording = false
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        recBtn.isEnabled = true; recBtn.text = "●  녹음 시작"; recBtn.setBackgroundColor(red)
        levelBar.progress = 0; statusText.setTextColor(fg)
        val sec = bytes / 2.0 / SR
        val label = "비명_${if (g == "M") "남자" else "여자"} ($num)"
        when {
            error != null && bytes == 0L -> { file.delete(); statusText.text = "녹음 실패 : $error" }
            sec < MIN_SEC -> { file.delete(); statusText.text = "너무 짧아 저장하지 않았습니다 (${"%.1f".format(sec)} s)" }
            else -> {
                val peakDb = if (peak > 0) 20 * log10(peak / 32768.0) else -90.0
                val at = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(
                    SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).parse(stamp) ?: Date())
                val m = readCsv()
                m[file.name] = listOf(file.name, g, num, spk, "%.3f".format(Locale.US, sec), "%.2f".format(Locale.US, peakDb), clipped,
                    sourceName, at, Build.MODEL.replace(',', ' ')).joinToString(",")
                writeCsv(m)
                prefs.edit().putInt("last_$g", max(prefs.getInt("last_$g", 0), num)).apply()
                statusText.text = "저장 : $label · ${"%.1f".format(sec)} s · 최대 ${"%.1f".format(peakDb)} dBFS" +
                        (if (clipped > 0) " · 클리핑 ${clipped}개(다시 녹음 권장)" else "") + (error?.let { " · 오류로 중단 : $it" } ?: "")
            }
        }
        refresh()
    }
}
