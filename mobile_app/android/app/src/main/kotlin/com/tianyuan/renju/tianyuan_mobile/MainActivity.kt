package com.tianyuan.renju.tianyuan_mobile

import android.graphics.Color
import android.media.AudioAttributes
import android.media.SoundPool
import android.os.Build
import android.os.Bundle
import android.view.WindowManager
import androidx.core.view.WindowCompat
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : FlutterActivity() {
    private val channelName = "com.tianyuan.renju/engine"
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private lateinit var engineMgr: MobileRenjuEngineManager
    private var soundPool: SoundPool? = null
    private val soundIds = HashMap<String, Int>()

    @Suppress("DEPRECATION")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // True full-bleed Edge-to-Edge across all Android / HarmonyOS / HyperOS screens (zero white bars or cutout strips!)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.statusBarColor = Color.TRANSPARENT
        window.navigationBarColor = Color.TRANSPARENT
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            window.attributes.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isNavigationBarContrastEnforced = false
            window.isStatusBarContrastEnforced = false
        }
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        engineMgr = MobileRenjuEngineManager(applicationContext)
        initAudioPool()

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, channelName).setMethodCallHandler { call, result ->
            when (call.method) {
                "init" -> {
                    scope.launch {
                        val info = engineMgr.initAll()
                        withContext(Dispatchers.Main) { result.success(info) }
                    }
                }
                "getAllForbidden" -> {
                    val grid = call.argument<ByteArray>("grid") ?: ByteArray(225)
                    val out = RenjuNativeBridge.nativeGetAllForbidden(grid)
                    result.success(out)
                }
                "getForbiddenDetail" -> {
                    val grid = call.argument<ByteArray>("grid") ?: ByteArray(225)
                    val r = call.argument<Int>("r") ?: 0
                    val c = call.argument<Int>("c") ?: 0
                    val out = RenjuNativeBridge.nativeGetForbiddenDetail(grid, r, c)
                    result.success(out.toList())
                }
                "checkWin" -> {
                    val grid = call.argument<ByteArray>("grid") ?: ByteArray(225)
                    val r = call.argument<Int>("r") ?: 0
                    val c = call.argument<Int>("c") ?: 0
                    val color = call.argument<Int>("color") ?: 1
                    val renju = if (call.argument<Boolean>("renjuRule") != false) 1 else 0
                    val exact = if (call.argument<Boolean>("exactFive") != false) 1 else 0
                    val out = RenjuNativeBridge.nativeCheckWin(grid, r, c, color, renju, exact)
                    result.success(out.toList())
                }
                "identifyOpening" -> {
                    val rs = (call.argument<List<Int>>("rs") ?: emptyList()).toIntArray()
                    val cs = (call.argument<List<Int>>("cs") ?: emptyList()).toIntArray()
                    val idx = RenjuNativeBridge.nativeIdentifyOpening(rs, cs, minOf(rs.size, cs.size))
                    result.success(idx)
                }
                "evalWdl" -> {
                    val grid = call.argument<ByteArray>("grid") ?: ByteArray(225)
                    val mc = call.argument<Int>("moveCount") ?: 0
                    val turn = call.argument<Int>("turn") ?: 1
                    val renju = if (call.argument<Boolean>("renjuRule") != false) 1 else 0
                    val out = RenjuNativeBridge.nativeEvalWdl(grid, mc, turn, renju, 0)
                    result.success(out.toList())
                }
                "search" -> {
                    val grid = call.argument<ByteArray>("grid") ?: ByteArray(225)
                    val mc = call.argument<Int>("moveCount") ?: 0
                    val color = call.argument<Int>("color") ?: 1
                    val renju = call.argument<Boolean>("renjuRule") ?: true
                    val center = call.argument<Boolean>("centerFirst") ?: true
                    val level = call.argument<String>("level") ?: "master"
                    val style = call.argument<Int>("styleCode") ?: 1
                    val budget = call.argument<Int>("budgetMs") ?: 1100
                    scope.launch {
                        val js = engineMgr.search(grid, mc, color, renju, center, level, style, budget)
                        withContext(Dispatchers.Main) { result.success(js) }
                    }
                }
                "requestStop" -> {
                    engineMgr.requestStop()
                    result.success(true)
                }
                "playSound" -> {
                    val name = call.argument<String>("name") ?: "black"
                    val vol = (call.argument<Double>("volume") ?: 0.8).toFloat().coerceIn(0f, 1f)
                    val sid = soundIds[name]
                    if (sid != null) {
                        soundPool?.play(sid, vol, vol, 1, 0, 1.0f)
                    }
                    result.success(true)
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun initAudioPool() {
        try {
            val attrs = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
            val pool = SoundPool.Builder().setMaxStreams(6).setAudioAttributes(attrs).build()
            soundPool = pool
            val mapping = mapOf(
                "black" to "flutter_assets/assets/audio/stone_black_0.wav",
                "white" to "flutter_assets/assets/audio/stone_white_0.wav",
                "win" to "flutter_assets/assets/audio/win.wav",
                "chime" to "flutter_assets/assets/audio/chime.wav"
            )
            for ((k, path) in mapping) {
                try {
                    assets.openFd(path).use { afd ->
                        soundIds[k] = pool.load(afd, 1)
                    }
                } catch (_: Throwable) {
                }
            }
        } catch (_: Throwable) {
        }
    }

    override fun onDestroy() {
        soundPool?.release()
        super.onDestroy()
    }
}
