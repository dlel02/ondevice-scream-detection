package edu.team2.acousticbench

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp

/**
 * 실험군별 추론 경로. 창 1개(15,600 샘플, 16 kHz) → YAMNet 521 점수.
 *
 *   B     yamnet_fp32.tflite                                   (전처리 log-mel 포함, FP32)
 *   C1    yamnet_fp16.tflite                                   (가중치 FP16)
 *   C2    yamnet_dint8.tflite                                  (동적 범위 INT8)
 *   C3L   c3_frontend_fp32 → c3_backbone_logit_int8 → 시그모이드 (전처리 FP32 + 본체 전체 INT8, 지연 확인용 · 정확도 미달)
 *   C3M3  c3_frontend_fp32 → c3_backbone_logit_m3 → 시그모이드  (전처리 FP32 + 본체 INT8, layer12~14·Dense FP32)
 *   C3A16 c3_frontend_fp32 → c3_backbone_logit_a16 → 시그모이드 (전처리 FP32 + 본체 활성값 16비트 · 가중치 8비트)
 *   C4    c3_frontend_fp32 → c4_backbone_logit_qat → 시그모이드 (전처리 FP32 + 본체 전체 INT8, 양자화 인식 학습)
 *
 * head_fp32.tflite([1,521] → [1,1])는 모든 실험군에 같은 것을 쓴다. headFile 로 다른 head(예 head_v2_fp32.tflite)를 고를 수 있다.
 */
class Pipeline(ctx: Context, val variant: String, threads: Int = 4, val headFile: String = HEAD) : Closeable {

    companion object {
        const val N = 521
        const val WINDOW = 15600
        val VARIANTS = linkedMapOf(
            "B" to listOf("yamnet_fp32.tflite"),
            "C1" to listOf("yamnet_fp16.tflite"),
            "C2" to listOf("yamnet_dint8.tflite"),
            "C3L" to listOf("c3_frontend_fp32.tflite", "c3_backbone_logit_int8.tflite"),
            "C3M3" to listOf("c3_frontend_fp32.tflite", "c3_backbone_logit_m3.tflite"),
            "C3A16" to listOf("c3_frontend_fp32.tflite", "c3_backbone_logit_a16.tflite"),
            "C4" to listOf("c3_frontend_fp32.tflite", "c4_backbone_logit_qat.tflite"),
        )
        const val HEAD = "head_fp32.tflite"
    }

    val files: List<String> = VARIANTS[variant] ?: error("알 수 없는 실험군: $variant")
    private val logit = files.size > 1                     // 전처리 분리 실험군(C3* · C4)은 본체가 logit을 내고 시그모이드는 여기서 계산
    val modelBytes: Long = (files + headFile).sumOf { f -> ctx.assets.openFd(f).use { it.declaredLength } }

    private fun opts(n: Int) = Interpreter.Options().apply { numThreads = n; useXNNPACK = true }
    private val stages = files.map { Interpreter(loadAsset(ctx, it), opts(threads)) }
    private val head = Interpreter(loadAsset(ctx, headFile), opts(1))

    private fun buf(n: Int) = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder())
    private val inBuf = buf(WINDOW)
    private val melBuf = buf(96 * 64)
    private val outBuf = buf(N)
    private val headIn = buf(N)
    private val headOut = buf(1)

    /** 창 1개 → 521 점수(확률). */
    fun scores(window: FloatArray): FloatArray {
        inBuf.rewind(); inBuf.asFloatBuffer().put(window, 0, WINDOW)
        outBuf.rewind()
        if (stages.size == 1) {
            stages[0].run(inBuf, outBuf)
        } else {
            melBuf.rewind()
            stages[0].run(inBuf, melBuf)
            melBuf.rewind()
            stages[1].run(melBuf, outBuf)
        }
        outBuf.rewind()
        val s = FloatArray(N)
        outBuf.asFloatBuffer().get(s)
        if (logit) for (i in 0 until N) s[i] = 1f / (1f + exp(-s[i]))
        return s
    }

    /** 평균 점수 521 → 비명 확률. */
    fun head(x: FloatArray): Float {
        headIn.rewind(); headIn.asFloatBuffer().put(x, 0, N)
        headOut.rewind()
        head.run(headIn, headOut)
        headOut.rewind()
        return headOut.asFloatBuffer().get(0)
    }

    override fun close() {
        stages.forEach { it.close() }
        head.close()
    }

    private fun loadAsset(ctx: Context, name: String): MappedByteBuffer =
        ctx.assets.openFd(name).use { fd ->
            FileInputStream(fd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }
}

/**
 * 판정 규칙(개발셋에서 F1 최대로 선정, 전 실험군 동일) : 최근 [pool]개 창 점수 평균 → head → 확률 ≥ [thr] 인 창이 연속 [k]개면 경보.
 * 클립 시작처럼 창이 [pool]개보다 적으면 있는 창만 평균한다(PC 평가 06_evaluate.py 와 같음).
 */
class Detector(private val p: Pipeline, private val pool: Int = 2, private val thr: Float = 0.85f, private val k: Int = 3) {
    data class Result(val prob: Float, val alarm: Boolean)

    private val ring = ArrayDeque<FloatArray>()
    private val pooled = FloatArray(Pipeline.N)
    private var run = 0

    fun reset() {
        ring.clear(); run = 0
    }

    fun process(window: FloatArray): Result {
        ring.addLast(p.scores(window))
        while (ring.size > pool) ring.removeFirst()
        java.util.Arrays.fill(pooled, 0f)
        for (v in ring) for (i in 0 until Pipeline.N) pooled[i] += v[i]
        val n = ring.size.toFloat()
        for (i in 0 until Pipeline.N) pooled[i] /= n
        val prob = p.head(pooled)
        run = if (prob >= thr) run + 1 else 0
        return Result(prob, run >= k)
    }
}
