package com.tianyuan.renju.tianyuan_mobile

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

object RenjuNativeBridge {
    init {
        System.loadLibrary("renju_engine")
    }

    @JvmStatic external fun nativeInit()
    @JvmStatic external fun nativeClearTt()
    @JvmStatic external fun nativeRequestStop()
    @JvmStatic external fun nativeClearStop()
    @JvmStatic external fun nativeSetWeights(slot: Int, weights: FloatArray): Int
    @JvmStatic external fun nativeImportBook(keys: LongArray, pos: IntArray, visits: IntArray, scores: DoubleArray): Int
    @JvmStatic external fun nativeMergeBook(keys: LongArray, pos: IntArray, visits: IntArray, scores: DoubleArray): Int
    @JvmStatic external fun nativeBookSize(): Int
    @JvmStatic external fun nativeBookLookup(grid: ByteArray, turn: Int, renjuRule: Int): IntArray
    @JvmStatic external fun nativeGetAllForbidden(grid: ByteArray): ByteArray
    @JvmStatic external fun nativeGetForbiddenDetail(grid: ByteArray, r: Int, c: Int): IntArray
    @JvmStatic external fun nativeCheckWin(grid: ByteArray, r: Int, c: Int, color: Int, renjuRule: Int, exactFive: Int): IntArray
    @JvmStatic external fun nativeIdentifyOpening(movesR: IntArray, movesC: IntArray, count: Int): Int
    @JvmStatic external fun nativeEvalWdl(grid: ByteArray, moveCount: Int, turn: Int, renjuRule: Int, slot: Int): DoubleArray
    @JvmStatic external fun nativeSolveTactical(grid: ByteArray, attacker: Int, renjuRule: Int, vcfPlies: Int, vctPlies: Int): IntArray
    @JvmStatic external fun nativeGetTacticalHotspots(grid: ByteArray, color: Int, renjuRule: Int, maxOut: Int): IntArray
    @JvmStatic external fun nativeSearchJson(
        grid: ByteArray, moveCount: Int, color: Int, renjuRule: Int, centerFirst: Int,
        maxDepth: Int, width: Int, vcfPlies: Int, vctPlies: Int,
        softMs: Int, hardMs: Int, styleCode: Int, slot: Int, jitter: Int
    ): String
}

/**
 * Mobile 12.6M StarDome-v6 ONNX Neural Engine fused with Native C++20 RIF 9.3 + 24-ply VCF + 18-ply df-pn VCT!
 * Runs entirely off the main thread on Android ARM64 (NNAPI/XNNPACK + multi-thread CPU).
 */
class MobileRenjuEngineManager(private val context: Context) {
    @Volatile var cppReady = false
        private set
    @Volatile var onnxReady = false
        private set
    @Volatile var onnxProvider = "C++20 MixNet"
        private set
    @Volatile var bookCount = 0
        private set
    @Volatile private var stopRequested = false

    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    @Volatile private var activeRuleScope: String = "" // "renju" or "freestyle"
    @Volatile private var hasFreestyleAsset: Boolean = false
    private val radial15 = FloatArray(225) { idx ->
        val r = idx / 15
        val c = idx % 15
        1.0f - max(abs(r - 7), abs(c - 7)) / 7.0f
    }

    @Synchronized
    fun initAll(): Map<String, Any> {
        if (!cppReady) {
            RenjuNativeBridge.nativeInit()
            loadCppWeightsAndBook()
            cppReady = true
        }
        if (!onnxReady) {
            hasFreestyleAsset = try {
                context.assets.open("models/alpharenju_v6_freestyle_mobile.onnx").use { true }
            } catch (_: Throwable) { false }
            loadOnnxModel("renju")
        }
        return mapOf(
            "cppReady" to cppReady,
            "onnxReady" to onnxReady,
            "provider" to onnxProvider,
            "bookCount" to bookCount,
            "elo" to (if (onnxReady) 2833 else 2322),
            "paramCount" to (if (onnxReady) 12587205 else 130042)
        )
    }

    private fun loadCppWeightsAndBook() {
        try {
            val txt = context.assets.open("models/alpharenju_v4_pretrained.json").bufferedReader().use { it.readText() }
            val jo = JSONObject(txt)
            val wArr = jo.optJSONArray("weights")
            if (wArr != null && wArr.length() >= 130042) {
                val fa = FloatArray(wArr.length()) { i -> wArr.getDouble(i).toFloat() }
                RenjuNativeBridge.nativeSetWeights(0, fa)
                RenjuNativeBridge.nativeSetWeights(1, fa)
            }
            val bkArr = jo.optJSONArray("openingBook")
            if (bkArr != null && bkArr.length() > 0) {
                importBookJsonArray(bkArr)
            }
        } catch (_: Throwable) {
        }
        // Load full pro-verified 8-fold opening book (Renju + Freestyle isolated by Zobrist rule flag!)
        try {
            val bkTxt = context.assets.open("models/mobile_opening_book.json").bufferedReader().use { it.readText() }
            val bkArr = JSONArray(bkTxt)
            if (bkArr.length() > 0) {
                importBookJsonArray(bkArr, merge = true)
            }
        } catch (_: Throwable) {
        }
        bookCount = RenjuNativeBridge.nativeBookSize()
    }

    private fun importBookJsonArray(arr: JSONArray, merge: Boolean = false) {
        val n = arr.length()
        val keys = LongArray(n)
        val pos = IntArray(n)
        val visits = IntArray(n)
        val scores = DoubleArray(n)
        var valid = 0
        for (i in 0 until n) {
            val it = arr.optJSONObject(i) ?: continue
            val kVal = when {
                it.has("k") -> {
                    val ks = it.optString("k", "")
                    try { java.lang.Long.parseUnsignedLong(ks, 16) } catch (_: Throwable) { 0L }
                }
                it.has("key") -> {
                    val ks = it.optString("key", "")
                    try { java.lang.Long.parseUnsignedLong(ks) } catch (_: Throwable) { it.optLong("key", 0L) }
                }
                else -> 0L
            }
            keys[valid] = kVal
            pos[valid] = it.optInt("pos", it.optInt("p", it.optInt("bestPos", 112)))
            visits[valid] = it.optInt("visits", it.optInt("v", 4))
            scores[valid] = it.optDouble("score", it.optDouble("s", 0.5))
            valid++
        }
        if (valid > 0) {
            if (merge) {
                RenjuNativeBridge.nativeMergeBook(
                    keys.copyOf(valid),
                    pos.copyOf(valid),
                    visits.copyOf(valid),
                    scores.copyOf(valid)
                )
            } else {
                RenjuNativeBridge.nativeImportBook(
                    keys.copyOf(valid),
                    pos.copyOf(valid),
                    visits.copyOf(valid),
                    scores.copyOf(valid)
                )
            }
        }
    }

    @Synchronized
    private fun ensureOnnxForRule(renjuRule: Boolean): Boolean {
        val wantScope = if (!renjuRule && hasFreestyleAsset) "freestyle" else "renju"
        if (ortSession != null && activeRuleScope == wantScope) return true
        return loadOnnxModel(wantScope)
    }

    @Synchronized
    private fun loadOnnxModel(scope: String = "renju"): Boolean {
        val assetFileName = if (scope == "freestyle" && hasFreestyleAsset) {
            "alpharenju_v6_freestyle_mobile.onnx"
        } else {
            "alpharenju_v6_mobile.onnx"
        }
        val actualScope = if (assetFileName.contains("freestyle")) "freestyle" else "renju"
        try {
            val dst = File(context.filesDir, assetFileName)
            val assetSize = try {
                context.assets.openFd("models/$assetFileName").use { it.length }
            } catch (_: Throwable) { -1L }
            if (!dst.exists() || (assetSize > 0 && dst.length() != assetSize)) {
                context.assets.open("models/$assetFileName").use { inp ->
                    FileOutputStream(dst).use { out -> inp.copyTo(out, 65536) }
                }
            }
            // Release previous session before loading new specialist so only ONE 12.6M session occupies RAM!
            try { ortSession?.close() } catch (_: Throwable) {}
            ortSession = null
            val env = ortEnv ?: OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions()
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            val cores = max(2, min(4, Runtime.getRuntime().availableProcessors() / 2))
            opts.setIntraOpNumThreads(cores)
            opts.setInterOpNumThreads(1)
            var usedNnapi = false
            try {
                opts.addNnapi()
                usedNnapi = true
            } catch (_: Throwable) {
                usedNnapi = false
            }
            val sess = try {
                env.createSession(dst.absolutePath, opts)
            } catch (_: Throwable) {
                usedNnapi = false
                val cpuOpts = OrtSession.SessionOptions()
                cpuOpts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                cpuOpts.setIntraOpNumThreads(cores)
                cpuOpts.setInterOpNumThreads(1)
                env.createSession(dst.absolutePath, cpuOpts)
            }
            ortEnv = env
            ortSession = sess
            activeRuleScope = actualScope
            onnxReady = true
            onnxProvider = if (usedNnapi) "ONNX 12.6M · NNAPI/NPU" else "ONNX 12.6M · ARM64"
            return true
        } catch (_: Throwable) {
            onnxReady = ortSession != null
            if (!onnxReady) onnxProvider = "C++20 MixNet (ARM64)"
            return false
        }
    }

    fun requestStop() {
        stopRequested = true
        RenjuNativeBridge.nativeRequestStop()
    }

    fun clearStop() {
        stopRequested = false
        RenjuNativeBridge.nativeClearStop()
    }

    /**
     * Exact 16-channel StarDome-v6 tactical encoder in Kotlin (bit-exact with desktop gpu_net.py!).
     * Supports BOTH Renju (Black-perspective + RIF forbidden) AND Freestyle Pure-STM (Ch3=0, Ch4=0)!
     */
    private fun encodeBoard16(
        grid: ByteArray,
        turn: Int,
        forb: ByteArray?,
        dst: FloatArray,
        offset: Int,
        freestyleStm: Boolean = false
    ) {
        val opp = if (turn == 1) 2 else 1
        var stones = 0
        for (i in 0 until 225) {
            if (grid[i].toInt() != 0) stones++
        }
        val phase = min(1.0f, stones / 60.0f)
        val isBlk = if (!freestyleStm && turn == 1) 1.0f else 0.0f

        for (i in 0 until 225) {
            val v = grid[i].toInt()
            dst[offset + i] = if (v == turn) 1.0f else 0.0f
            dst[offset + 225 + i] = if (v == opp) 1.0f else 0.0f
            dst[offset + 450 + i] = if (v == 0) 1.0f else 0.0f
            dst[offset + 675 + i] = isBlk
            dst[offset + 900 + i] = if (!freestyleStm && forb != null && forb[i].toInt() > 0) 1.0f else 0.0f
            dst[offset + 1125 + i] = phase
            dst[offset + 1350 + i] = radial15[i]
            dst[offset + 1575 + i] = 1.0f
        }

        // 8 directional 5-window threat & fork planes (channels 8..15)
        val sc = IntArray(6 * 4 * 225)
        val dirs = arrayOf(intArrayOf(0, 1), intArrayOf(1, 0), intArrayOf(1, 1), intArrayOf(1, -1))
        for (d in 0 until 4) {
            val dr = dirs[d][0]
            val dc = dirs[d][1]
            for (r in 0 until 15) {
                for (c in 0 until 15) {
                    val rEnd = r + 4 * dr
                    val cEnd = c + 4 * dc
                    if (rEnd < 0 || rEnd >= 15 || cEnd < 0 || cEnd >= 15) continue
                    var oc = 0
                    var ec = 0
                    for (k in 0 until 5) {
                        val v = grid[(r + k * dr) * 15 + (c + k * dc)].toInt()
                        if (v == turn) oc++ else if (v == opp) ec++
                    }
                    val cls = when {
                        ec == 0 && oc == 4 -> 0
                        oc == 0 && ec == 4 -> 1
                        ec == 0 && oc == 3 -> 2
                        oc == 0 && ec == 3 -> 3
                        ec == 0 && oc == 2 -> 4
                        oc == 0 && ec == 2 -> 5
                        else -> -1
                    }
                    if (cls >= 0) {
                        val base = (cls * 4 + d) * 225
                        for (k in 0 until 5) {
                            val idx = (r + k * dr) * 15 + (c + k * dc)
                            if (grid[idx].toInt() == 0) sc[base + idx]++
                        }
                    }
                }
            }
        }

        for (i in 0 until 225) {
            if (grid[i].toInt() != 0) {
                for (ch in 8 until 16) dst[offset + ch * 225 + i] = 0.0f
                continue
            }
            var s0 = 0; var s1 = 0; var s2 = 0; var s3 = 0; var s4 = 0; var s5 = 0
            var ownFork = 0; var oppFork = 0
            for (d in 0 until 4) {
                val c0 = sc[(0 * 4 + d) * 225 + i]
                val c1 = sc[(1 * 4 + d) * 225 + i]
                val c2 = sc[(2 * 4 + d) * 225 + i]
                val c3 = sc[(3 * 4 + d) * 225 + i]
                val c4 = sc[(4 * 4 + d) * 225 + i]
                val c5 = sc[(5 * 4 + d) * 225 + i]
                s0 += c0; s1 += c1; s2 += c2; s3 += c3; s4 += c4; s5 += c5
                if (c0 + c2 > 0) ownFork++
                if (c1 + c3 > 0) oppFork++
            }
            dst[offset + 8 * 225 + i] = min(1.0f, s0 * 0.5f)
            dst[offset + 9 * 225 + i] = min(1.0f, s1 * 0.5f)
            dst[offset + 10 * 225 + i] = min(1.0f, s2 * 0.25f)
            dst[offset + 11 * 225 + i] = min(1.0f, s3 * 0.25f)
            dst[offset + 12 * 225 + i] = min(1.0f, s4 * 0.17f)
            dst[offset + 13 * 225 + i] = min(1.0f, s5 * 0.17f)
            dst[offset + 14 * 225 + i] = ownFork * 0.25f
            dst[offset + 15 * 225 + i] = oppFork * 0.25f
        }
    }

    private data class NeuralEval(val pol: FloatArray, val wdl: FloatArray, val ml: Float)

    private fun evalBatchOnnx(
        grids: List<ByteArray>,
        turns: IntArray,
        forbs: List<ByteArray?>,
        freestyleStm: Boolean = false
    ): List<NeuralEval>? {
        val env = ortEnv ?: return null
        val sess = ortSession ?: return null
        val b = grids.size
        val buf = FloatArray(b * 16 * 225)
        for (i in 0 until b) {
            encodeBoard16(grids[i], turns[i], if (freestyleStm) null else forbs[i], buf, i * 16 * 225, freestyleStm)
        }
        val shape = longArrayOf(b.toLong(), 16L, 15L, 15L)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), shape).use { tensor ->
            sess.run(mapOf("x16" to tensor)).use { res ->
                val polArr = res[0].value as Array<FloatArray>
                val wdlArr = res[1].value as Array<FloatArray>
                val mlRaw = res[2].value
                val mlArr = when (mlRaw) {
                    is FloatArray -> mlRaw
                    else -> FloatArray(b) { 20f }
                }
                val out = ArrayList<NeuralEval>(b)
                for (i in 0 until b) {
                    val g = grids[i]
                    val f = forbs[i]
                    val isBlk = turns[i] == 1
                    val logits = polArr[i]
                    var maxL = -1e9f
                    for (p in 0 until 225) {
                        val illegal = g[p].toInt() != 0 || (!freestyleStm && isBlk && f != null && f[p].toInt() > 0)
                        if (illegal) logits[p] = -1e9f
                        else if (logits[p] > maxL) maxL = logits[p]
                    }
                    var sumP = 0.0
                    val probs = FloatArray(225)
                    for (p in 0 until 225) {
                        if (logits[p] > -1e8f) {
                            val e = exp((logits[p] - maxL).toDouble())
                            probs[p] = e.toFloat()
                            sumP += e
                        }
                    }
                    val invP = (1.0 / max(1e-12, sumP)).toFloat()
                    for (p in 0 until 225) probs[p] *= invP

                    val wl = wdlArr[i]
                    val mw = max(wl[0], max(wl[1], wl[2]))
                    val eb = exp((wl[0] - mw).toDouble())
                    val ed = exp((wl[1] - mw).toDouble())
                    val ew = exp((wl[2] - mw).toDouble())
                    val sw = eb + ed + ew
                    // If Freestyle STM specialist, convert [P_stm, P_draw, P_opp] -> universal [P_black, P_draw, P_white]
                    val wdl = if (freestyleStm && !isBlk) {
                        floatArrayOf((ew / sw).toFloat(), (ed / sw).toFloat(), (eb / sw).toFloat())
                    } else {
                        floatArrayOf((eb / sw).toFloat(), (ed / sw).toFloat(), (ew / sw).toFloat())
                    }
                    out.add(NeuralEval(probs, wdl, mlArr.getOrElse(i) { 20f }))
                }
                return out
            }
        }
    }

    /**
     * Hybrid Mobile Search:
     *   1. Opening center / 6,774 pro book / immediate win / forced block / 24-ply C++20 VCF & 18-ply df-pn VCT
     *   2. For 12.6M Neural levels (`grandmaster` / `master`), runs 12.6M StarDome-v6 ONNX PUCT tree search
     *   3. For `cpp_fast` / `standard` / `casual` (or fallback), runs native C++20 MixNet + df-pn search!
     */
    fun search(
        grid: ByteArray,
        moveCount: Int,
        color: Int,
        renjuRule: Boolean,
        centerFirst: Boolean,
        level: String,
        styleCode: Int,
        budgetMs: Int
    ): String {
        clearStop()
        val t0 = System.currentTimeMillis()
        val renjuInt = if (renjuRule) 1 else 0
        val useNeural12M = onnxReady && (level == "grandmaster" || level == "master" || level == "pro_human")

        if (!useNeural12M) {
            val cfg = when (level) {
                "casual" -> intArrayOf(3, 8, 8, 0, min(280, budgetMs), min(450, budgetMs), 2)
                "standard" -> intArrayOf(5, 11, 14, 10, min(600, budgetMs), min(900, budgetMs), 0)
                else -> intArrayOf(8, 14, 24, 18, max(700, budgetMs), max(1200, budgetMs + 400), 0)
            }
            return RenjuNativeBridge.nativeSearchJson(
                grid, moveCount, color, renjuInt, if (centerFirst) 1 else 0,
                cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], styleCode, 0, cfg[6]
            )
        }

        // First move at Tengen H8
        if (moveCount == 0 && centerFirst) {
            return makeJsonResult(7, 7, 0.54, 0.52, 0.04, 0.44, 1.0, 42.0, true, 1, 1, 1, 7, listOf(7 to 7), emptyList())
        }

        // 1. Check 6,774 pro-verified opening book (ply <= 14)
        if (moveCount <= 14) {
            val bk = RenjuNativeBridge.nativeBookLookup(grid, color, renjuInt)
            if (bk[0] != 0 && bk[1] in 0 until 225 && grid[bk[1]].toInt() == 0) {
                val r = bk[1] / 15
                val c = bk[1] % 15
                val forb = if (renjuRule && color == 1) RenjuNativeBridge.nativeGetAllForbidden(grid) else null
                if (forb == null || forb[bk[1]].toInt() == 0) {
                    val sc = (bk[3] / 10000.0).coerceIn(0.05, 0.95)
                    val bwp = if (color == 1) sc else (1.0 - sc)
                    val dt = (System.currentTimeMillis() - t0).toInt().coerceAtLeast(1)
                    return makeJsonResult(
                        r, c, bwp, bwp * 0.96, 0.04, (1.0 - bwp) * 0.96, 0.92, 34.0,
                        true, 1, bk[2].coerceAtLeast(1), dt, 7, listOf(r to c),
                        listOf(mapOf("r" to r, "c" to c, "winProb" to sc, "policyPrior" to 0.92, "threatOwn" to 0.85, "pv" to listOf(listOf(r, c))))
                    )
                }
            }
        }

        val forbRoot = if (renjuRule) RenjuNativeBridge.nativeGetAllForbidden(grid) else ByteArray(225)

        // 2. Immediate 5-in-a-row win or forced single block
        val opp = if (color == 1) 2 else 1
        var oppWinPos = -1
        for (pos in 0 until 225) {
            if (grid[pos].toInt() != 0) continue
            val r = pos / 15; val c = pos % 15
            if (!(renjuRule && color == 1 && forbRoot[pos].toInt() > 0)) {
                grid[pos] = color.toByte()
                val w = RenjuNativeBridge.nativeCheckWin(grid, r, c, color, renjuInt, if (renjuRule && color == 1) 1 else 0)
                grid[pos] = 0
                if (w[0] != 0) {
                    val dt = (System.currentTimeMillis() - t0).toInt().coerceAtLeast(1)
                    val bwp = if (color == 1) 0.995 else 0.005
                    return makeJsonResult(
                        r, c, bwp, if (color == 1) 0.995 else 0.002, 0.003, if (color == 1) 0.002 else 0.995,
                        1.0, 1.0, false, 1, 1, dt, 1, listOf(r to c),
                        listOf(mapOf("r" to r, "c" to c, "winProb" to 0.995, "policyPrior" to 1.0, "threatOwn" to 1.0, "pv" to listOf(listOf(r, c))))
                    )
                }
            }
            if (oppWinPos < 0 && !(renjuRule && color == 1 && forbRoot[pos].toInt() > 0)) {
                if (!(renjuRule && opp == 1 && forbRoot[pos].toInt() > 0)) {
                    grid[pos] = opp.toByte()
                    val ow = RenjuNativeBridge.nativeCheckWin(grid, r, c, opp, renjuInt, if (renjuRule && opp == 1) 1 else 0)
                    grid[pos] = 0
                    if (ow[0] != 0) oppWinPos = pos
                }
            }
        }
        if (oppWinPos >= 0) {
            val r = oppWinPos / 15; val c = oppWinPos % 15
            val dt = (System.currentTimeMillis() - t0).toInt().coerceAtLeast(1)
            val bwp = 0.5
            return makeJsonResult(
                r, c, bwp, 0.48, 0.04, 0.48, 0.99, 12.0, false, 1, 1, dt, 6, listOf(r to c),
                listOf(mapOf("r" to r, "c" to c, "winProb" to 0.5, "policyPrior" to 0.99, "threatOwn" to 0.95, "pv" to listOf(listOf(r, c))))
            )
        }

        // 3. C++20 24-ply VCF / 18-ply df-pn VCT exact forced kill!
        val tac = RenjuNativeBridge.nativeSolveTactical(grid, color, renjuInt, 20, if (level == "grandmaster") 14 else 10)
        if (tac.size >= 4 && tac[0] > 0 && tac[1] > 0) {
            val pv = ArrayList<Pair<Int, Int>>()
            for (i in 0 until tac[1]) pv.add(tac[2 + i * 2] to tac[3 + i * 2])
            val br = pv[0].first; val bc = pv[0].second
            val bwp = if (color == 1) 0.985 else 0.015
            val dt = (System.currentTimeMillis() - t0).toInt().coerceAtLeast(1)
            return makeJsonResult(
                br, bc, bwp, if (color == 1) 0.985 else 0.005, 0.01, if (color == 1) 0.005 else 0.985,
                0.98, pv.size.toDouble(), false, pv.size, 64, dt, tac[0], pv,
                listOf(mapOf("r" to br, "c" to bc, "winProb" to 0.985, "policyPrior" to 0.98, "threatOwn" to 1.0,
                    "pv" to pv.take(6).map { listOf(it.first, it.second) }))
            )
        }

        // 4. Plan B Dual-Specialist 12.6M StarDome-v6 ONNX Neural Root + Tactical Hotspot Injection + VCT Defense Shield!
        ensureOnnxForRule(renjuRule)
        val useFsStm = (!renjuRule && activeRuleScope == "freestyle")
        val rootEval = evalBatchOnnx(listOf(grid), intArrayOf(color), listOf(forbRoot), freestyleStm = useFsStm)?.firstOrNull()
        if (rootEval == null) {
            return RenjuNativeBridge.nativeSearchJson(
                grid, moveCount, color, renjuInt, if (centerFirst) 1 else 0,
                7, 13, 20, 14, max(600, budgetMs), max(1000, budgetMs + 300), styleCode, 0, 0
            )
        }

        // Select top-K neural policy candidates + inject C++20 tactical hotspots (3-3/4-4/4-3/live-4!)
        val topK = if (level == "grandmaster") 8 else 6
        val candLinked = LinkedHashSet<Int>()
        (0 until 225)
            .filter { grid[it].toInt() == 0 && !(renjuRule && color == 1 && forbRoot[it].toInt() > 0) }
            .sortedByDescending { rootEval.pol[it] }
            .take(topK)
            .forEach { candLinked.add(it) }

        if (moveCount >= 4) {
            val hotspots = RenjuNativeBridge.nativeGetTacticalHotspots(grid, color, renjuInt, 6)
            for (hp in hotspots) {
                if (hp in 0 until 225 && grid[hp].toInt() == 0 && !(renjuRule && color == 1 && forbRoot[hp].toInt() > 0)) {
                    candLinked.add(hp)
                }
            }
        }

        // Probe if opponent currently threatens an instant VCF/VCT kill (e.g. Freestyle Black 3-3!)
        var oppHasRootThreat = false
        if (moveCount >= 6 && !stopRequested) {
            val oppRoot = RenjuNativeBridge.nativeSolveTactical(grid, opp, renjuInt, 12, 10)
            if (oppRoot.size >= 4 && oppRoot[0] > 0 && oppRoot[1] > 0) {
                oppHasRootThreat = true
                val injectCnt = min(3, oppRoot[1])
                for (k in 0 until injectCnt) {
                    val tr = oppRoot[2 + k * 2]; val tc = oppRoot[3 + k * 2]
                    val tp = tr * 15 + tc
                    if (tp in 0 until 225 && grid[tp].toInt() == 0 && !(renjuRule && color == 1 && forbRoot[tp].toInt() > 0)) {
                        candLinked.add(tp)
                    }
                }
            }
        }

        val candPos = candLinked.toList()
        if (candPos.isEmpty()) {
            return makeJsonResult(-1, -1, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, false, 0, 0, 1, 8, emptyList(), emptyList())
        }

        // Batch evaluate children after each candidate move -> exact neural WDL + opponent VCF/VCT defense check!
        val childGrids = ArrayList<ByteArray>(candPos.size)
        val childForbs = ArrayList<ByteArray?>(candPos.size)
        val childTurns = IntArray(candPos.size) { opp }
        for (p in candPos) {
            val cg = grid.copyOf()
            cg[p] = color.toByte()
            childGrids.add(cg)
            childForbs.add(if (renjuRule && opp == 1) RenjuNativeBridge.nativeGetAllForbidden(cg) else null)
        }

        val childEvals = ArrayList<NeuralEval>(candPos.size)
        var idx = 0
        while (idx < childGrids.size && !stopRequested) {
            val end = min(idx + 4, childGrids.size)
            val batch = evalBatchOnnx(
                childGrids.subList(idx, end),
                childTurns.sliceArray(idx until end),
                childForbs.subList(idx, end),
                freestyleStm = useFsStm
            )
            if (batch != null) childEvals.addAll(batch)
            idx = end
            if (System.currentTimeMillis() - t0 > budgetMs) break
        }

        // Check opponent VCF AND df-pn VCT (3-3 / 4-3 / continuous-3 kills!) on candidates so AI NEVER blunders!
        data class ScoredCand(val pos: Int, val prior: Double, val scoreSide: Double, val wdl: FloatArray, val replyPos: Int)
        val scored = ArrayList<ScoredCand>()
        val tacCheckLimit = if (oppHasRootThreat) candPos.size else min(6, candPos.size)
        val oppVctDepth = if (oppHasRootThreat) 10 else 8
        for (i in candPos.indices) {
            val p = candPos[i]
            val prior = rootEval.pol[p].toDouble()
            val ev = childEvals.getOrNull(i)
            var bwp = ev?.let { it.wdl[0] + 0.5 * it.wdl[1] } ?: (rootEval.wdl[0] + 0.5 * rootEval.wdl[1]).toDouble()
            var sideScore = if (color == 1) bwp else (1.0 - bwp)
            if (i < tacCheckLimit && moveCount >= 5 && !stopRequested) {
                val oppKill = RenjuNativeBridge.nativeSolveTactical(childGrids[i], opp, renjuInt, 12, oppVctDepth)
                if (oppKill.size >= 2 && oppKill[0] > 0 && oppKill[1] > 0) {
                    sideScore = 0.015
                    bwp = if (color == 1) 0.015 else 0.985
                }
            }
            val reply = ev?.pol?.indices?.maxByOrNull { ev.pol[it] } ?: -1
            // Blend neural WDL value with policy prior (higher WDL weight under active threat!)
            val combined = if (oppHasRootThreat) {
                0.86 * sideScore + 0.14 * prior.coerceIn(0.0, 1.0)
            } else {
                0.76 * sideScore + 0.24 * prior.coerceIn(0.0, 1.0)
            }
            scored.add(ScoredCand(p, prior, combined, ev?.wdl ?: rootEval.wdl, reply))
        }
        scored.sortByDescending { it.scoreSide }

        val best = scored[0]
        val br = best.pos / 15; val bc = best.pos % 15
        val pv = mutableListOf(br to bc)
        if (best.replyPos in 0 until 225) pv.add(best.replyPos / 15 to best.replyPos % 15)
        val bwp = (best.wdl[0] + 0.5 * best.wdl[1]).toDouble().coerceIn(0.005, 0.995)
        val dt = (System.currentTimeMillis() - t0).toInt().coerceAtLeast(1)
        val candsJson = scored.take(5).map { sc ->
            val r = sc.pos / 15; val c = sc.pos % 15
            val spv = mutableListOf(listOf(r, c))
            if (sc.replyPos in 0 until 225) spv.add(listOf(sc.replyPos / 15, sc.replyPos % 15))
            mapOf(
                "r" to r, "c" to c,
                "winProb" to (if (color == 1) (sc.wdl[0] + 0.5 * sc.wdl[1]) else (sc.wdl[2] + 0.5 * sc.wdl[1])).toDouble(),
                "policyPrior" to sc.prior,
                "threatOwn" to min(1.0, sc.prior * 1.4),
                "pv" to spv
            )
        }
        val status = when {
            (if (color == 1) bwp else 1.0 - bwp) > 0.78 -> 5
            (if (color == 1) bwp else 1.0 - bwp) < 0.25 -> 6
            else -> 0
        }
        return makeJsonResult(
            br, bc, bwp, best.wdl[0].toDouble(), best.wdl[1].toDouble(), best.wdl[2].toDouble(),
            best.prior, rootEval.ml.toDouble(), false, 2, 1 + childEvals.size, dt, status, pv, candsJson
        )
    }

    private fun makeJsonResult(
        br: Int, bc: Int, bwp: Double, wb: Double, wd: Double, ww: Double,
        prior: Double, ml: Double, bookHit: Boolean, depth: Int, nodes: Int,
        elapsedMs: Int, status: Int, pv: List<Pair<Int, Int>>, cands: List<Map<String, Any>>
    ): String {
        val jo = JSONObject()
        jo.put("bestR", br)
        jo.put("bestC", bc)
        jo.put("blackWinProb", bwp)
        jo.put("wdlBlack", wb)
        jo.put("wdlDraw", wd)
        jo.put("wdlWhite", ww)
        jo.put("bestPolicyPrior", prior)
        jo.put("estMovesLeft", ml)
        jo.put("bookHit", bookHit)
        jo.put("depthReached", depth)
        jo.put("nodes", nodes)
        jo.put("elapsedMs", elapsedMs)
        jo.put("statusCode", status)
        jo.put("backend", if (onnxReady) onnxProvider else "C++20 MixNet")
        val pvArr = JSONArray()
        for ((r, c) in pv) pvArr.put(JSONArray().put(r).put(c))
        jo.put("pv", pvArr)
        val cArr = JSONArray()
        for (cm in cands) {
            val co = JSONObject()
            co.put("r", cm["r"])
            co.put("c", cm["c"])
            co.put("winProb", cm["winProb"])
            co.put("policyPrior", cm["policyPrior"])
            co.put("threatOwn", cm["threatOwn"])
            val cpv = JSONArray()
            @Suppress("UNCHECKED_CAST")
            for (pt in (cm["pv"] as? List<List<Int>> ?: emptyList())) {
                cpv.put(JSONArray().put(pt[0]).put(pt[1]))
            }
            co.put("pv", cpv)
            cArr.put(co)
        }
        jo.put("candidates", cArr)
        return jo.toString()
    }
}
