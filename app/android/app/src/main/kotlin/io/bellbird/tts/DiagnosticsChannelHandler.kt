package io.bellbird.tts

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

internal fun isBenchmarkTargetStillInstalled(
    modelsDir: File,
    boundaryDir: File,
    modelSourceKey: String,
    modelName: String,
    trustedPublicKeys: List<ByteArray>,
    currentAppVersionCode: Long,
    deviceHexagonArch: String,
    expectedLocalFileStamp: String? = null,
): Boolean {
    val source = modelSourceKey.trim()
    val name = modelName.trim()
    if (name.isEmpty()) return false
    return when {
        source == "private_files" -> {
            if (!isQttsFilename(name)) return false
            val f = File(modelsDir, name)
            if (!f.isFile || BbpackInstaller.hasSymlinkInRelativeChain(modelsDir, name)) {
                return false
            }
            val expected = expectedLocalFileStamp?.trim().orEmpty()
            if (expected.isEmpty()) return false
            BbpackInstaller.computeLocalQttsStamp(f) == expected
        }
        source.startsWith("bbpack:") -> {
            val parts = source.split(':')
            if (parts.size != 3 || !BbpackInstaller.isSafePackId(parts[1])) return false
            val packDir = File(modelsDir, parts[1])
            if (!packDir.isDirectory) return false
            val verified = BbpackInstaller.verifyInstalledPackDir(
                packDir = packDir,
                boundaryDir = boundaryDir,
                trustedPublicKeys = trustedPublicKeys,
                currentAppVersionCode = currentAppVersionCode,
                deviceHexagonArch = deviceHexagonArch,
            )
            verified != null &&
                verified.sourceKey == source &&
                verified.manifest.modelFile == name
        }
        else -> true
    }
}

internal class DiagnosticsChannelHandler(
    private val activity: Activity,
    private val appContext: Context,
    private val executor: ExecutorService,
    private val activityDestroyed: AtomicBoolean,
) : TtsMethodHandler {
    companion object {
        internal const val REQ_SAVE_SELF_CHECK = 4103
        private val selfCheckGate = SelfCheckGate()
    }

    private class PendingReply(
        private val result: MethodChannel.Result,
        val cancelPayload: Any?,
    ) {
        private val replied = AtomicBoolean(false)

        fun complete(payload: Any?): Boolean {
            if (!replied.compareAndSet(false, true)) return false
            runCatching { result.success(payload) }
            return true
        }
    }

    private val pendingReplies = ConcurrentHashMap.newKeySet<PendingReply>()
    private val pendingExportRef = AtomicReference<PendingReply?>(null)
    private var selfCheckId = 0L
    private var selfCheckClip: PublicSelfCheck? = null

    private fun registerReply(result: MethodChannel.Result, cancelPayload: Any?): PendingReply {
        val pending = PendingReply(result, cancelPayload)
        pendingReplies.add(pending)
        return pending
    }

    private fun completeReply(
        pending: PendingReply,
        payload: Any?,
        synchronous: Boolean = false,
    ) {
        if (synchronous) {
            pendingReplies.remove(pending)
            pending.complete(payload)
            return
        }
        activity.runOnUiThread {
            pendingReplies.remove(pending)
            pending.complete(payload)
        }
    }

    override fun handle(call: MethodCall, result: MethodChannel.Result): Boolean {
        when (call.method) {
            "runSelfCheck" -> {
                if (call.arguments != null) result.success(null) else runSelfCheck(result)
            }
            "runModelBenchmark" -> runModelBenchmark(result)
            "getModelBenchmarks" -> {
                val pending = registerReply(result, cancelPayload = emptyMap<String, Any?>())
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { completeReply(pending, emptyMap<String, Any?>(), synchronous = true) },
                ) {
                    val records = runCatching { VoicePreferences.loadModelBenchmarks(appContext) }
                        .getOrDefault(emptyMap())
                    completeReply(pending, records)
                }
            }
            "exportSelfCheck" -> exportSelfCheck(call.arguments, result)
            "discardSelfCheck" -> {
                if (call.arguments == selfCheckId.toString()) selfCheckClip = null
                result.success(null)
            }
            "getStartupSnapshot" -> {
                result.success(
                    mapOf(
                        "appLanguage" to VoicePreferences.getAppLanguage(appContext),
                        "readingSetup" to readingSetupMap(),
                        "paletteKey" to VoicePreferences.getLastUiPalette(appContext),
                        "title" to VoicePreferences.getLastUiTitle(appContext),
                    ),
                )
            }
            "saveUiAppearance" -> {
                VoicePreferences.saveLastUiAppearance(
                    appContext,
                    paletteKey = call.argument<String>("paletteKey"),
                    title = call.argument<String>("title"),
                )
                result.success(null)
            }
            "getDiagnosticSnapshot" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(null) },
                ) {
                    val snapshot = runCatching { buildDiagnosticSnapshot(appContext) }.getOrNull()
                    activity.runOnUiThread { result.success(snapshot?.toMap()) }
                }
            }
            "getEngineStatus" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                ) {
                    val status = EngineBridge.getEngineStatus(appContext)
                    activity.runOnUiThread { result.success(status) }
                }
            }
            "getDeviceModelGuideInfo" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                ) {
                    val info = DeviceModelGuide.collect(appContext)
                    activity.runOnUiThread { result.success(info.toMap()) }
                }
            }
            "openExternalUrl" -> {
                result.success(openExternalUrl(call.argument<String>("url")))
            }
            "readingSetup" -> result.success(readingSetupMap())
            "openTtsSettings" -> {
                val general = call.argument<Boolean>("general") == true
                val destination = if (general) Settings.ACTION_SETTINGS else "com.android.settings.TTS_SETTINGS"
                val opened = launchFirstResolvable(listOf(Intent(destination)))
                if (opened) VoicePreferences.markSetupOpened(appContext)
                result.success(
                    when {
                        opened && general -> "general"
                        opened -> "tts"
                        !general && canOpen(Intent(Settings.ACTION_SETTINGS)) -> "manual"
                        else -> "failed"
                    },
                )
            }
            "openHyperOsBatterySettings" -> result.success(openHyperOsBatterySettings())
            "openHyperOsAutoStartSettings" -> result.success(launchFirstResolvable(autoStartIntents()))
            else -> return false
        }
        return true
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode != REQ_SAVE_SELF_CHECK) return false
        val pending = pendingExportRef.getAndSet(null) ?: return true
        val uri = data?.data
        val clip = selfCheckClip
        if (resultCode != Activity.RESULT_OK || uri == null || uri.scheme != "content" || clip == null) {
            selfCheckGate.endExport()
            completeReply(pending, if (resultCode == Activity.RESULT_CANCELED) null else false, synchronous = true)
            return true
        }
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {
                selfCheckGate.endExport()
                completeReply(pending, false, synchronous = true)
            },
        ) {
            var saved = false
            try {
                saved = runCatching {
                    checkNotNull(activity.contentResolver.openOutputStream(uri, "wt")).use(clip::writeTo)
                }.isSuccess
            } finally {
                val finalSaved = saved
                activity.runOnUiThread {
                    selfCheckGate.endExport()
                    completeReply(
                        pending,
                        if (activityDestroyed.get()) null else finalSaved,
                        synchronous = true,
                    )
                }
            }
        }
        return true
    }

    override fun onDestroy() {
        selfCheckClip = null
        pendingExportRef.getAndSet(null)?.let { pending ->
            selfCheckGate.endExport()
            completeReply(pending, null, synchronous = true)
        }
        for (pending in pendingReplies.toList()) {
            completeReply(pending, pending.cancelPayload, synchronous = true)
        }
    }

    internal fun appDetailsIntent(): Intent =
        Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
            data = Uri.fromParts("package", activity.packageName, null)
        }

    internal fun launchFirstResolvable(intents: List<Intent>): Boolean {
        for (intent in intents) {
            try {
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                activity.startActivity(intent)
                return true
            } catch (_: Exception) {
                // Try next fallback intent
            }
        }
        return false
    }

    private fun readingSetupMap(): Map<String, Any?> = mapOf(
        "enabled" to VoicePreferences.isDefaultSystemTts(appContext),
        "opened" to VoicePreferences.hasOpenedSetup(appContext),
        "autoStart" to autoStartIntents().any(::canOpen),
    )

    private fun runSelfCheck(result: MethodChannel.Result) {
        val id = selfCheckGate.begin() ?: return result.success(null)
        selfCheckId = id
        selfCheckClip = null
        Diagnostics.selfCheck = null
        val pending = registerReply(result, cancelPayload = null)
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {
                selfCheckGate.complete(false)
                completeReply(pending, null, synchronous = true)
            },
        ) {
            val clip = runCatching { PublicSelfCheck.run(appContext) }.getOrNull()
            // Capture the completed run before releasing the gate. A later run
            // must never supply the verdict for this clip.
            val snapshot = runCatching { buildDiagnosticSnapshot(appContext) }.getOrNull()
            activity.runOnUiThread {
                val alive = !activityDestroyed.get()
                val exportable = alive && snapshot != null && clip != null
                selfCheckGate.complete(exportable)
                if (alive) {
                    selfCheckClip = if (exportable) clip else null
                    completeReply(
                        pending,
                        snapshot?.toMap(if (exportable) id else null),
                        synchronous = true,
                    )
                } else {
                    completeReply(pending, null, synchronous = true)
                }
            }
        }
    }

    private fun runModelBenchmark(result: MethodChannel.Result) {
        if (selfCheckGate.begin() == null) {
            result.success(mapOf("ok" to false, "code" to "BUSY"))
            return
        }
        selfCheckClip = null
        Diagnostics.selfCheck = null
        val cancelPayload = mapOf("ok" to false, "code" to "CANCELLED")
        val pending = registerReply(result, cancelPayload = cancelPayload)
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {
                selfCheckGate.complete(false)
                completeReply(pending, cancelPayload, synchronous = true)
            },
        ) {
            var payload: Map<String, Any?> = mapOf("ok" to false, "code" to "FAILED")
            try {
                val clip = runCatching { PublicSelfCheck.run(appContext) }.getOrNull()
                val check = Diagnostics.selfCheck
                val status = runCatching { EngineBridge.getEngineStatus(appContext) }
                    .getOrDefault(emptyMap())
                val guide = runCatching { DeviceModelGuide.hardware() }.getOrNull()
                val rtf = computeRealTimeFactor(benchmarkDurationMs(check), check?.audioMs ?: 0.0)
                val ready = status["ready"] == true
                val modelName = (status["modelName"] as? String).orEmpty().trim()
                val modelSourceKey = (status["modelSourceKey"] as? String).orEmpty().trim()
                payload = when {
                    !ready -> mapOf("ok" to false, "code" to "ENGINE_NOT_READY")
                    clip == null || check?.outcome != Outcome.DONE || rtf == null || modelName.isEmpty() ->
                        mapOf("ok" to false, "code" to "FAILED")
                    else -> {
                        val htpActive = status["htpActive"] as? Boolean
                        val chipCode = guide?.displaySocCode.orEmpty()
                        val hexagonArch = guide?.hexagonArch.orEmpty()
                        val testedAtMs = System.currentTimeMillis()
                        val stillInstalled = runCatching {
                            isBenchmarkTargetStillInstalled(
                                modelsDir = File(appContext.filesDir, "models"),
                                boundaryDir = appContext.filesDir,
                                modelSourceKey = modelSourceKey,
                                modelName = modelName,
                                trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                                currentAppVersionCode = DeviceModelGuide.appVersionCode(appContext),
                                deviceHexagonArch = guide?.hexagonArch.orEmpty(),
                                expectedLocalFileStamp = EngineBridge.activeLocalFileStamp(),
                            )
                        }.getOrDefault(false)
                        if (!stillInstalled) {
                            mapOf("ok" to false, "code" to "ENGINE_NOT_READY")
                        } else {
                            runCatching {
                                VoicePreferences.saveModelBenchmark(
                                    context = appContext,
                                    modelSourceKey = modelSourceKey,
                                    modelName = modelName,
                                    rtf = rtf,
                                    firstPcmMs = check.firstPcmMs,
                                    htpActive = htpActive,
                                    chipCode = chipCode,
                                    hexagonArch = hexagonArch,
                                    testedAtMs = testedAtMs,
                                )
                            }
                            mapOf(
                                "ok" to true,
                                "code" to "OK",
                                "modelKey" to VoicePreferences.benchmarkRecordKey(modelSourceKey, modelName),
                                "modelName" to modelName,
                                "modelSourceKey" to modelSourceKey,
                                "rtf" to rtf,
                                "firstPcmMs" to check.firstPcmMs,
                                "htpActive" to htpActive,
                                "chipCode" to chipCode,
                                "hexagonArch" to hexagonArch,
                                "testedAtMs" to testedAtMs,
                            )
                        }
                    }
                }
            } finally {
                // Always release the main-thread-only SelfCheckGate on the UI thread
                // after the worker finishes, even if the Activity is destroyed.
                val finalPayload = payload
                activity.runOnUiThread {
                    selfCheckGate.complete(false)
                    completeReply(
                        pending,
                        if (activityDestroyed.get()) cancelPayload else finalPayload,
                        synchronous = true,
                    )
                }
            }
        }
    }

    private fun exportSelfCheck(id: Any?, result: MethodChannel.Result) {
        if (id != selfCheckId.toString() || selfCheckClip == null || !selfCheckGate.beginExport(selfCheckId)) {
            return result.success(false)
        }
        val pending = registerReply(result, cancelPayload = null)
        if (!pendingExportRef.compareAndSet(null, pending)) {
            selfCheckGate.endExport()
            completeReply(pending, false, synchronous = true)
            return
        }
        try {
            @Suppress("DEPRECATION")
            activity.startActivityForResult(
                Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "audio/wav"
                    putExtra(Intent.EXTRA_TITLE, "Bellbird-Self-Check.wav")
                },
                REQ_SAVE_SELF_CHECK,
            )
        } catch (_: Exception) {
            if (pendingExportRef.compareAndSet(pending, null)) {
                selfCheckGate.endExport()
                completeReply(pending, false, synchronous = true)
            }
        }
    }

    private fun canOpen(intent: Intent): Boolean {
        val info = activity.packageManager.resolveActivity(intent, PackageManager.MATCH_DEFAULT_ONLY)
            ?.activityInfo ?: return false
        return info.exported && info.enabled
    }

    private fun openHyperOsBatterySettings(): Boolean {
        val candidates = listOf(
            Intent().apply {
                component = ComponentName(
                    "com.miui.powerkeeper",
                    "com.miui.powerkeeper.ui.HiddenAppsConfigActivity",
                )
                putExtra("package_name", activity.packageName)
                putExtra("package_label", "Bellbird")
            },
            Intent("miui.intent.action.POWER_HIDE_MODE_APP_LIST"),
            Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS),
            appDetailsIntent(),
        )
        return launchFirstResolvable(candidates)
    }

    private fun autoStartIntents() = listOf(
        Intent().apply {
            component = ComponentName(
                "com.miui.securitycenter",
                "com.miui.permcenter.autostart.AutoStartManagementActivity",
            )
        },
        Intent("miui.intent.action.OP_AUTO_START"),
    )

    private fun openExternalUrl(rawUrl: String?): Boolean {
        if (!isAllowedExternalUrl(rawUrl)) return false
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(rawUrl!!.trim())).apply {
            addCategory(Intent.CATEGORY_BROWSABLE)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            activity.startActivity(intent)
            true
        } catch (_: ActivityNotFoundException) {
            false
        } catch (_: SecurityException) {
            false
        } catch (_: Exception) {
            false
        }
    }
}
