package io.bellbird.tts

import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

internal enum class Route { PREVIEW, SYSTEM, AIDL_SINGLE, SELF_CHECK }
internal enum class Outcome { DONE, CANCELLED, OPEN_FAILED, READ_FAILED, REJECTED, PLAYBACK_FAILED, FAILED }
internal enum class InitState { UNKNOWN, LOADING, MISSING, INVALID_MODEL, OPEN_FAILED, STAGE_FAILED, READY }
internal enum class PackState { UNKNOWN, NONE, UNVERIFIED, VERIFIED }
internal enum class Stage { UNKNOWN, EMPTY, FAILED, INVALID_MANIFEST, STAGED, VERIFIED }
internal enum class Exit { UNKNOWN, LOW_MEMORY, CRASH, CRASH_NATIVE, ANR, USER, OTHER }
internal enum class Target {
    V69, V73, V75, V79, V81, V85, UNKNOWN;

    companion object {
        fun fromTag(tag: String) = entries.firstOrNull {
            it != UNKNOWN && tag == "qnn:${it.name.lowercase()}"
        } ?: UNKNOWN
    }
}

// No strings, exception objects, Maps, application contexts or callbacks in the snapshot.
internal data class EngineFacts(
    val init: InitState = InitState.UNKNOWN,
    val pack: PackState = PackState.UNKNOWN,
    val signatureRejected: Boolean? = null,
    val packCode: Long? = null,
    val source: ModelSourceTier? = null,
    val qnnPlugin: Boolean? = null,
    val accelStage: Stage = Stage.UNKNOWN,
    val anchorReload: Boolean? = null,
    val anchorBefore: Boolean? = null,
    val packInit: InitState = InitState.UNKNOWN,
) {
    fun preparing(tier: ModelSourceTier, version: Long?, isPack: Boolean = false) = copy(
        source = tier,
        packCode = version ?: packCode,
        accelStage = Stage.UNKNOWN,
        init = InitState.LOADING,
        packInit = if (isPack) InitState.LOADING else packInit,
    )

    // Keep the last attempted pack's result even when a different tier/fallback wins.
    fun progress(state: InitState) = copy(
        init = state,
        packInit = if (packInit == InitState.LOADING) state else packInit,
    )
}

internal data class EnvironmentFacts(
    val coreCode: Int,
    val sdk: Int,
    val processBits: Int,
    val pageBytes: Long?,
    val target: Target,
    val cdspVisible: Boolean?,
    val previousExit: Exit,
    val htpActive: Boolean?,
    val batch4: Boolean?,
    val defaultAnchor: Boolean?,
)

internal data class StreamFacts(
    val route: Route,
    val first: Boolean,
    val outcome: Outcome,
    val firstPcmMs: Long?,
    val underruns: Int?,
    val health: PcmHealth?,
    val observation: Observation? = null,
    val audioMs: Double = 0.0,
    val elapsedMs: Double? = null,
)

internal fun computeRealTimeFactor(elapsedMs: Double?, audioMs: Double): Double? {
    if (elapsedMs == null || !elapsedMs.isFinite() || elapsedMs <= 0.0) return null
    if (!audioMs.isFinite() || audioMs <= 0.0) return null
    val rtf = elapsedMs / audioMs
    return if (rtf.isFinite() && rtf > 0.0) rtf else null
}

internal fun benchmarkDurationMs(check: StreamFacts?): Double? =
    check?.observation?.totalMs?.takeIf { it.isFinite() && it > 0.0 } ?: check?.elapsedMs

internal class RecentStreams {
    private val entries = ArrayDeque<StreamFacts>()
    private val first = AtomicBoolean(true)

    fun begin(route: Route, sampleRate: Int) = StreamMeasurement(route, first.getAndSet(false), this, sampleRate)

    @Synchronized fun record(entry: StreamFacts) {
        if (entries.size == 3) entries.removeFirst()
        entries.addLast(entry)
    }

    @Synchronized fun snapshot(): List<StreamFacts> = entries.reversed()
}

internal class StreamMeasurement(
    private val route: Route,
    private val first: Boolean,
    private val history: RecentStreams,
    private val sampleRate: Int,
) {
    private val meter = PcmMeter(sampleRate)
    private val start = System.nanoTime()
    private var latency: Long? = null
    private var observation: Observation? = null
    private var samples = 0L
    var outcome = Outcome.OPEN_FAILED

    fun capture(handle: Long) {
        observation = runCatching { decodeObservation(EngineBridge.nativeObservation(handle)) }.getOrNull()
    }

    fun add(bytes: ByteArray, length: Int) {
        if (latency == null) latency = (System.nanoTime() - start) / 1_000_000
        samples += length.coerceIn(0, bytes.size) / 2
        meter.add(bytes, length)
    }

    fun finish(cancelled: Boolean, underruns: Int? = null): StreamFacts {
        val elapsed = (System.nanoTime() - start) / 1_000_000.0
        return StreamFacts(
            route, first, if (cancelled) Outcome.CANCELLED else outcome,
            latency, underruns?.takeIf { route == Route.PREVIEW && it >= 0 }, meter.finish(),
            observation, samples * 1000.0 / sampleRate, elapsed,
        ).also { if (route != Route.SELF_CHECK) history.record(it) }
    }
}

internal object Diagnostics {
    // Only the serialized EngineBridge initialization path writes these immutable facts.
    @Volatile var engine = EngineFacts()
    val streams = RecentStreams()
    @Volatile var previous: Breadcrumb? = null
    @Volatile var selfCheck: StreamFacts? = null
}

internal fun Double?.decimal(places: Int) =
    if (this == null || !isFinite()) "unknown" else String.format(Locale.ROOT, "%.${places}f", this)

// Render once from the same facts that supply the UI verdict. Report layout
// and localization can then evolve independently.
internal data class DiagnosticSnapshot(val report: String, val verdict: Verdict?) {
    fun toMap(exportId: Long? = null) = buildMap {
        put("report", report)
        put("verdict", verdict?.name)
        if (exportId != null) put("exportId", exportId.toString())
    }
}

internal fun diagnosticSnapshot(
    env: EnvironmentFacts, engine: EngineFacts, streams: List<StreamFacts>,
    previous: Breadcrumb? = null, inventory: Observation? = null, check: StreamFacts? = null,
): DiagnosticSnapshot {
    val result = check?.let(::verdict)
    val report = buildString {
        appendLine("## Bellbird diagnostics v2")
        appendLine("```text")
        appendLine("core_code=${env.coreCode}")
        appendLine("sdk=${env.sdk}")
        appendLine("process_bits=${env.processBits}")
        appendLine("page_bytes=${env.pageBytes ?: "unknown"}")
        appendLine("target=${env.target}")
        appendLine("cdsp_visible=${env.cdspVisible ?: "unknown"}")
        appendLine("previous_exit=${env.previousExit}")
        appendLine("previous_stage=${previous?.phase ?: "unknown"}")
        appendLine("stage_count=${previous?.count ?: "unknown"}")
        appendLine("pack=${engine.pack}")
        appendLine("signature_rejected=${engine.signatureRejected ?: "unknown"}")
        appendLine("pack_code=${engine.packCode ?: "unknown"}")
        appendLine("pack_init=${engine.packInit}")
        appendLine("source=${engine.source ?: "unknown"}")
        appendLine("qnn_plugin=${engine.qnnPlugin ?: "unknown"}")
        appendLine("accel_stage=${engine.accelStage}")
        appendLine("init=${engine.init}")
        appendLine("htp_active=${env.htpActive ?: "unknown"}")
        appendLine("batch4=${env.batch4 ?: "unknown"}")
        appendLine("anchor_before=${engine.anchorBefore ?: "unknown"}")
        appendLine("anchor_reload=${engine.anchorReload ?: "unknown"}")
        appendLine("default_anchor=${env.defaultAnchor ?: "unknown"}")
        appendLine("streams=${streams.size}")
        if (inventory != null) {
            appendLine("[INVENTORY]")
            appendGraphs(inventory.ops, inventory = true)
        }
        for ((i, stream) in (listOfNotNull(check) + streams).withIndex()) {
            appendLine()
            if (stream.route == Route.SELF_CHECK) {
                appendLine("[SELF_CHECK]")
                appendLine("protocol=1 outcome=${stream.outcome} verdict=$result")
            } else {
                appendLine("[${if (check == null) i + 1 else i}] ${stream.route} ${stream.outcome}")
            }
            appendLine("first=${stream.first}")
            appendLine("first_pcm_ms=${stream.firstPcmMs ?: "unknown"}")
            appendLine("underruns=${stream.underruns ?: "unknown"}")
            val pcm = stream.health
            appendLine("peak_abs=${pcm?.peakAbs ?: "unknown"}")
            appendLine("clip_count=${pcm?.clipCount ?: "unknown"}")
            appendLine("hard_jump_count=${pcm?.hardJumpCount ?: "unknown"}")
            appendLine("body_rms_dbfs=${pcm?.bodyDb.decimal(1)}")
            appendLine("tail_rms_dbfs=${pcm?.tailDb.decimal(1)}")
            appendLine("tail_hf_ratio=${pcm?.tailHfRatio.decimal(3)}")
            appendObservation(stream)
        }
        append("```")
    }
    return DiagnosticSnapshot(report, result)
}
