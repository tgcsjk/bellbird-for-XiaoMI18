package io.bellbird.tts

import android.content.Context
import android.os.Build
import java.io.File
import java.util.Locale

const val MODEL_GUIDE_BASE_URL = "https://keanji-x.github.io/bellbird/download.html"
const val MODEL_GUIDE_OTHER_URL = "$MODEL_GUIDE_BASE_URL?chip=other"
const val DETECT_APK_FILENAME = "Bellbird-Detect.apk"

const val CHIP_SUPPORT_SUPPORTED = "supported"
const val CHIP_SUPPORT_UNSUPPORTED = "unsupported"
const val CHIP_SUPPORT_NEEDS_ADAPTATION = "needs_adaptation"

const val UNSUPPORTED_REASON_V69_NO_W4A16 = "v69_no_w4a16"
const val UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED = "mediatek_npu_closed"
const val UNSUPPORTED_REASON_NON_QUALCOMM_NPU = "non_qualcomm_npu"

private val W4A16_HEXAGON_ARCHES = setOf("v73", "v75", "v79", "v81", "v85")
private val LEGACY_PRE_V73_QCOM_CODES = setOf("SM8350", "SM8250", "SM8150")

/**
 * Read-only hardware identity & model target info returned to Flutter. Pure resolution logic lives
 * in [resolveDeviceModelGuideInfo] for deterministic JVM unit testing.
 */
data class DeviceModelGuideInfo(
    val socModel: String,
    val hardware: String,
    val board: String,
    val displaySocCode: String,
    val chipNameZh: String,
    val chipNameEn: String,
    val vendor: String = "",
    val targetTag: String,
    val hexagonArch: String,
    val supportTier: String,
    val chipSupportState: String = CHIP_SUPPORT_NEEDS_ADAPTATION,
    val unsupportedReason: String = "",
    val recommendedPackFilename: String,
    val downloadUrl: String,
    val installedPackCount: Int = 0,
    val engineReady: Boolean = false,
    val appVersionCode: Long = 0L,
) {
    fun toMap(): Map<String, Any> = mapOf(
        "socModel" to socModel,
        "hardware" to hardware,
        "board" to board,
        "displaySocCode" to displaySocCode,
        "chipNameZh" to chipNameZh,
        "chipNameEn" to chipNameEn,
        "vendor" to vendor,
        "targetTag" to targetTag,
        "hexagonArch" to hexagonArch,
        "supportTier" to supportTier,
        "chipSupportState" to chipSupportState,
        "unsupportedReason" to unsupportedReason,
        "recommendedPackFilename" to recommendedPackFilename,
        "downloadUrl" to downloadUrl,
        "installedPackCount" to installedPackCount,
        "engineReady" to engineReady,
        "appVersionCode" to appVersionCode,
    )
}

internal data class SocGuideSpec(
    val canonicalCode: String,
    val vendor: String,
    val modelPrefixes: List<String>,
    val socIds: Map<Int, String>,
    val chipNameZh: String,
    val chipNameEn: String,
    val targetTag: String,
    val hexagonArch: String,
    val supportTier: String,
    val recommendedPackFilename: String = "",
    val chipQueryParam: String = "other",
) {
    val downloadUrl: String
        get() = "$MODEL_GUIDE_BASE_URL?chip=$chipQueryParam"
}

/**
 * Mirrors `crates/voice-hal/soc_registry.toml` so Core APK chip self-identification stays aligned
 * with the Rust HAL & Bellbird-Detect without touching the frozen C-ABI contract.
 */
internal val SOC_GUIDE_SPECS: List<SocGuideSpec> = listOf(
    SocGuideSpec(
        canonicalCode = "SM8950",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM8950"),
        socIds = mapOf(735 to "SM8950"),
        chipNameZh = "第六代骁龙 8 至尊版",
        chipNameEn = "Snapdragon 8 Elite Gen 6",
        targetTag = "qnn:v85",
        hexagonArch = "v85",
        supportTier = "verified",
        chipQueryParam = "v85",
    ),
    SocGuideSpec(
        canonicalCode = "SM8850",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM8850"),
        socIds = mapOf(660 to "SM8850"),
        chipNameZh = "骁龙 8 至尊版 Gen 5",
        chipNameEn = "Snapdragon 8 Elite Gen 5",
        targetTag = "qnn:v81",
        hexagonArch = "v81",
        supportTier = "compat",
        recommendedPackFilename = "",
        chipQueryParam = "v81",
    ),
    SocGuideSpec(
        canonicalCode = "SM8750",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM8750"),
        socIds = mapOf(618 to "SM8750", 639 to "SM8750P"),
        chipNameZh = "骁龙 8 至尊版",
        chipNameEn = "Snapdragon 8 Elite",
        targetTag = "qnn:v79",
        hexagonArch = "v79",
        supportTier = "verified",
        recommendedPackFilename = "",
        chipQueryParam = "v79",
    ),
    SocGuideSpec(
        canonicalCode = "SM8650",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM8650Q", "SM8650"),
        socIds = mapOf(557 to "SM8650", 696 to "SM8650Q"),
        chipNameZh = "骁龙 8 Gen 3",
        chipNameEn = "Snapdragon 8 Gen 3",
        targetTag = "qnn:v75",
        hexagonArch = "v75",
        supportTier = "compat",
        recommendedPackFilename = "",
        chipQueryParam = "v75",
    ),
    SocGuideSpec(
        canonicalCode = "SM8550",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM8550"),
        socIds = mapOf(519 to "SM8550"),
        chipNameZh = "骁龙 8 Gen 2",
        chipNameEn = "Snapdragon 8 Gen 2",
        targetTag = "qnn:v73",
        hexagonArch = "v73",
        supportTier = "compat",
        recommendedPackFilename = "",
        chipQueryParam = "v73",
    ),
    SocGuideSpec(
        canonicalCode = "SM8475",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM8475"),
        socIds = mapOf(530 to "SM8475", 531 to "SM8475P"),
        chipNameZh = "骁龙 8+ Gen 1",
        chipNameEn = "Snapdragon 8+ Gen 1",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "verified",
        recommendedPackFilename = "",
        chipQueryParam = "v69",
    ),
    SocGuideSpec(
        canonicalCode = "SM8450",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM8450"),
        socIds = mapOf(457 to "SM8450", 482 to "SM8450"),
        chipNameZh = "骁龙 8 Gen 1",
        chipNameEn = "Snapdragon 8 Gen 1",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "compat",
        recommendedPackFilename = "",
        chipQueryParam = "v69",
    ),
    SocGuideSpec(
        canonicalCode = "SM8635",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM8635"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 8s Gen 3",
        chipNameEn = "Snapdragon 8s Gen 3",
        targetTag = "qnn:v73",
        hexagonArch = "v73",
        supportTier = "detect_only",
    ),
    SocGuideSpec(
        canonicalCode = "SM8735",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM8735"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 8s Gen 4",
        chipNameEn = "Snapdragon 8s Gen 4",
        targetTag = "qnn:v73",
        hexagonArch = "v73",
        supportTier = "detect_only",
    ),
    SocGuideSpec(
        canonicalCode = "SM7675",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM7675"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 7+ Gen 3",
        chipNameEn = "Snapdragon 7+ Gen 3",
        targetTag = "qnn:v73",
        hexagonArch = "v73",
        supportTier = "detect_only",
    ),
    SocGuideSpec(
        canonicalCode = "SM7475",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM7475"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 7+ Gen 2",
        chipNameEn = "Snapdragon 7+ Gen 2",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "detect_only",
        chipQueryParam = "v69",
    ),
    SocGuideSpec(
        canonicalCode = "SM7550",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM7550"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 7 Gen 3",
        chipNameEn = "Snapdragon 7 Gen 3",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "detect_only",
        chipQueryParam = "v69",
    ),
    SocGuideSpec(
        canonicalCode = "SM7635",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM7635"),
        socIds = mapOf(636 to "SM7635"),
        chipNameZh = "骁龙 7s Gen 3",
        chipNameEn = "Snapdragon 7s Gen 3",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "detect_only",
        chipQueryParam = "v69",
    ),
    SocGuideSpec(
        canonicalCode = "SM7450",
        vendor = "qualcomm",
        modelPrefixes = listOf("SM7450"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 7 Gen 1",
        chipNameEn = "Snapdragon 7 Gen 1",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "detect_only",
        chipQueryParam = "v69",
    ),
    SocGuideSpec(
        canonicalCode = "MT6991",
        vendor = "mediatek",
        modelPrefixes = listOf("MT6991"),
        socIds = emptyMap(),
        chipNameZh = "天玑 9400+",
        chipNameEn = "Dimensity 9400+",
        targetTag = "vulkan:compute",
        hexagonArch = "",
        supportTier = "detect_only",
        recommendedPackFilename = "",
        chipQueryParam = "mt6991",
    ),
)

private val QCOM_SM_TOKEN_REGEX = Regex("(?<![A-Z0-9])(SM\\d{4}[A-Z]?)(?![A-Z0-9])")
private val REGISTERED_NON_SM_TOKENS: List<Pair<SocGuideSpec, String>> = SOC_GUIDE_SPECS
    .flatMap { spec ->
        spec.modelPrefixes
            .filterNot { it.startsWith("SM") }
            .map { prefix -> spec to prefix.uppercase(Locale.ROOT) }
    }
    .sortedByDescending { it.second.length }

private data class NonQualcommVendorRule(
    val vendor: String,
    val unsupportedReason: String,
    val pattern: Regex,
)

private val QCOM_VENDOR_REGEX = Regex(
    "(?<![A-Z0-9])(QCOM|QUALCOMM|QTI|SM\\d{4}[A-Z]?|QCS\\d{4}|QCM\\d{4}|SDM\\d{3}|APQ\\d{4}|MSM\\d{4})(?![A-Z0-9])",
)

private val NON_QUALCOMM_VENDOR_RULES: List<NonQualcommVendorRule> = listOf(
    NonQualcommVendorRule(
        vendor = "mediatek",
        unsupportedReason = UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED,
        pattern = Regex("(?<![A-Z0-9])(MT\\d{4}[A-Z]?|MEDIATEK|DIMENSITY\\w*|HELIO\\w*)(?![A-Z0-9])"),
    ),
    NonQualcommVendorRule(
        vendor = "hisilicon",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        pattern = Regex("(?<![A-Z0-9])(KIRIN\\w*|HI\\d{4}[A-Z]?|HI36A0)(?![A-Z0-9])"),
    ),
    NonQualcommVendorRule(
        vendor = "samsung",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        pattern = Regex("(?<![A-Z0-9])(EXYNOS\\w*|S5E\\d{4}[A-Z]?)(?![A-Z0-9])"),
    ),
    NonQualcommVendorRule(
        vendor = "google",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        pattern = Regex("(?<![A-Z0-9])(TENSOR\\w*|GS\\d{3})(?![A-Z0-9])"),
    ),
    NonQualcommVendorRule(
        vendor = "unisoc",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        pattern = Regex("(?<![A-Z0-9])(UNISOC|UMS\\d{4}[A-Z]?)(?![A-Z0-9])"),
    ),
    NonQualcommVendorRule(
        vendor = "xiaomi",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        pattern = Regex("(?<![A-Z0-9])XRING\\w*(?![A-Z0-9])"),
    ),
)

private val GENERIC_HARDWARE_PLACEHOLDERS = setOf("", "unknown", "qcom", "default")

internal fun isAllowedExternalUrl(rawUrl: String?): Boolean = isAllowedBellbirdWebUrl(rawUrl)

private fun cleanDeviceProp(raw: String?): String {
    val trimmed = raw?.trim().orEmpty()
    return if (trimmed.equals("unknown", ignoreCase = true)) "" else trimmed
}

private fun matchSocByTokens(vararg sources: String): Pair<SocGuideSpec, String>? {
    for (source in sources) {
        if (source.isBlank()) continue
        val upper = source.uppercase(Locale.ROOT)
        for (match in QCOM_SM_TOKEN_REGEX.findAll(upper)) {
            val token = match.groupValues[1]
            val spec = SOC_GUIDE_SPECS.firstOrNull { candidate ->
                candidate.modelPrefixes.any { prefix ->
                    token == prefix ||
                        (token.startsWith(prefix) && token.length == prefix.length + 1 && token.last().isLetter())
                }
            }
            if (spec != null) {
                return spec to token
            }
        }
        for ((spec, prefix) in REGISTERED_NON_SM_TOKENS) {
            val regex = Regex("(?<![A-Z0-9])(${Regex.escape(prefix)}[A-Z]?)(?![A-Z0-9])")
            val match = regex.find(upper)
            if (match != null) {
                return spec to match.groupValues[1]
            }
        }
    }
    return null
}

private fun matchLegacyPreV73QcomToken(vararg sources: String): String? {
    for (source in sources) {
        if (source.isBlank()) continue
        val upper = source.uppercase(Locale.ROOT)
        for (match in QCOM_SM_TOKEN_REGEX.findAll(upper)) {
            val token = match.groupValues[1]
            val isLegacy = LEGACY_PRE_V73_QCOM_CODES.any { base ->
                token == base ||
                    (token.startsWith(base) && token.length == base.length + 1 && token.last().isLetter())
            }
            if (isLegacy) {
                return token
            }
        }
    }
    return null
}

private fun hasPositiveQualcommVendorEvidence(vararg sources: String): Boolean {
    for (source in sources) {
        if (source.isBlank()) continue
        if (QCOM_VENDOR_REGEX.containsMatchIn(source.uppercase(Locale.ROOT))) {
            return true
        }
    }
    return false
}

private fun matchNonQualcommVendorHeuristic(vararg sources: String): NonQualcommVendorRule? {
    for (source in sources) {
        if (source.isBlank()) continue
        val upper = source.uppercase(Locale.ROOT)
        for (rule in NON_QUALCOMM_VENDOR_RULES) {
            if (rule.pattern.containsMatchIn(upper)) {
                return rule
            }
        }
    }
    return null
}

private fun classifyRegisteredSpec(spec: SocGuideSpec): Pair<String, String> = when {
    spec.vendor == "qualcomm" &&
        spec.hexagonArch in W4A16_HEXAGON_ARCHES &&
        spec.supportTier in setOf("verified", "compat") ->
        CHIP_SUPPORT_SUPPORTED to ""
    spec.vendor == "qualcomm" && spec.hexagonArch == "v69" ->
        CHIP_SUPPORT_UNSUPPORTED to UNSUPPORTED_REASON_V69_NO_W4A16
    spec.vendor == "mediatek" ->
        CHIP_SUPPORT_UNSUPPORTED to UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED
    spec.vendor != "qualcomm" ->
        CHIP_SUPPORT_UNSUPPORTED to UNSUPPORTED_REASON_NON_QUALCOMM_NPU
    else ->
        CHIP_SUPPORT_NEEDS_ADAPTATION to ""
}

private fun matchSocBySysfsId(socId: Int?): Pair<SocGuideSpec, String>? {
    if (socId == null || socId <= 0) return null
    val spec = SOC_GUIDE_SPECS.firstOrNull { it.socIds.containsKey(socId) } ?: return null
    val displayCode = spec.socIds[socId] ?: spec.canonicalCode
    return spec to displayCode
}

private fun fallbackDisplaySocCode(socModel: String, hardware: String, board: String): String {
    for (candidate in listOf(socModel, hardware, board)) {
        val trimmed = candidate.trim()
        if (trimmed.lowercase(Locale.ROOT) !in GENERIC_HARDWARE_PLACEHOLDERS) {
            return trimmed
        }
    }
    return listOf(socModel, hardware, board).firstOrNull { it.isNotBlank() }.orEmpty()
}

internal fun resolveDeviceModelGuideInfo(
    socModel: String?,
    hardware: String?,
    board: String?,
    sysfsSocId: Int? = null,
    installedPackCount: Int = 0,
    engineReady: Boolean = false,
): DeviceModelGuideInfo {
    val cleanSocModel = cleanDeviceProp(socModel)
    val cleanHardware = cleanDeviceProp(hardware)
    val cleanBoard = cleanDeviceProp(board)

    val tokenMatch = matchSocByTokens(cleanSocModel, cleanHardware, cleanBoard)
    val hasQcomVendor = (tokenMatch != null && tokenMatch.first.vendor == "qualcomm") ||
        hasPositiveQualcommVendorEvidence(cleanSocModel, cleanHardware)
    val nonQcomRuleFromPrimary = matchNonQualcommVendorHeuristic(cleanSocModel, cleanHardware)
    val nonQcomRule = nonQcomRuleFromPrimary
        ?: if (!hasQcomVendor) matchNonQualcommVendorHeuristic(cleanBoard) else null
    val isKnownNonQcom = (tokenMatch != null && tokenMatch.first.vendor != "qualcomm") ||
        nonQcomRuleFromPrimary != null

    // Cross-field vendor conflict (e.g. SM8750 + hardware=mt6991): fail-closed to needs_adaptation,
    // never authorize download when primary vendor signals contradict each other.
    if (tokenMatch != null && tokenMatch.first.vendor == "qualcomm" && nonQcomRuleFromPrimary != null) {
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = fallbackDisplaySocCode(cleanSocModel, cleanHardware, cleanBoard),
            chipNameZh = "",
            chipNameEn = "",
            vendor = "",
            targetTag = "unknown",
            hexagonArch = "",
            supportTier = "unknown",
            chipSupportState = CHIP_SUPPORT_NEEDS_ADAPTATION,
            unsupportedReason = "",
            recommendedPackFilename = "",
            downloadUrl = MODEL_GUIDE_OTHER_URL,
            installedPackCount = installedPackCount,
            engineReady = engineReady,
        )
    }

    // Mirror Rust HAL (`crates/voice-hal/src/soc_registry.rs`): only consult Qualcomm sysfs
    // `soc_id` when not contradicted by a known non-Qualcomm token or primary vendor signal.
    val sysfsMatch = if (!isKnownNonQcom) matchSocBySysfsId(sysfsSocId) else null

    // Fail-closed cross-signal safety (parity with Rust HAL `SocIdentityResolution::Conflict`):
    // - If a registered Qualcomm token and Qualcomm sysfs soc_id DISAGREE, NEVER promote to
    //   `supported`. Keep a stricter `detect_only` / non-supported downgrade if sysfs reports one
    //   (e.g. spoofed SM8750 vs SM7635), otherwise fail-closed to `needs_adaptation`.
    // - If only numeric sysfs soc_id matches without positive Qualcomm vendor evidence, do NOT
    //   authorize as `supported`; fail-closed to `needs_adaptation`.
    if (tokenMatch != null && sysfsMatch != null &&
        tokenMatch.first.canonicalCode != sysfsMatch.first.canonicalCode
    ) {
        val (sysSpec, sysDisplayCode) = sysfsMatch
        val (sysState, sysReason) = classifyRegisteredSpec(sysSpec)
        if (sysSpec.supportTier == "detect_only" || sysState != CHIP_SUPPORT_SUPPORTED) {
            return DeviceModelGuideInfo(
                socModel = cleanSocModel,
                hardware = cleanHardware,
                board = cleanBoard,
                displaySocCode = sysDisplayCode,
                chipNameZh = sysSpec.chipNameZh,
                chipNameEn = sysSpec.chipNameEn,
                vendor = sysSpec.vendor,
                targetTag = sysSpec.targetTag,
                hexagonArch = sysSpec.hexagonArch,
                supportTier = sysSpec.supportTier,
                chipSupportState = if (sysState == CHIP_SUPPORT_UNSUPPORTED) {
                    CHIP_SUPPORT_UNSUPPORTED
                } else {
                    CHIP_SUPPORT_NEEDS_ADAPTATION
                },
                unsupportedReason = if (sysState == CHIP_SUPPORT_UNSUPPORTED) sysReason else "",
                recommendedPackFilename = "",
                downloadUrl = MODEL_GUIDE_OTHER_URL,
                installedPackCount = installedPackCount,
                engineReady = engineReady,
            )
        }
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = fallbackDisplaySocCode(cleanSocModel, cleanHardware, cleanBoard),
            chipNameZh = "",
            chipNameEn = "",
            vendor = "qualcomm",
            targetTag = "unknown",
            hexagonArch = "",
            supportTier = "unknown",
            chipSupportState = CHIP_SUPPORT_NEEDS_ADAPTATION,
            unsupportedReason = "",
            recommendedPackFilename = "",
            downloadUrl = MODEL_GUIDE_OTHER_URL,
            installedPackCount = installedPackCount,
            engineReady = engineReady,
        )
    }

    val resolved = when {
        tokenMatch != null -> tokenMatch
        sysfsMatch != null && hasQcomVendor -> sysfsMatch
        else -> null
    }

    if (resolved != null) {
        val (spec, displayCode) = resolved
        val (supportState, unsupportedReason) = classifyRegisteredSpec(spec)
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = displayCode,
            chipNameZh = spec.chipNameZh,
            chipNameEn = spec.chipNameEn,
            vendor = spec.vendor,
            targetTag = spec.targetTag,
            hexagonArch = spec.hexagonArch,
            supportTier = spec.supportTier,
            chipSupportState = supportState,
            unsupportedReason = unsupportedReason,
            recommendedPackFilename = spec.recommendedPackFilename,
            downloadUrl = spec.downloadUrl,
            installedPackCount = installedPackCount,
            engineReady = engineReady,
        )
    }

    val legacyQcomToken = matchLegacyPreV73QcomToken(cleanSocModel, cleanHardware, cleanBoard)
    if (legacyQcomToken != null) {
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = legacyQcomToken,
            chipNameZh = "",
            chipNameEn = "",
            vendor = "qualcomm",
            targetTag = "unknown",
            hexagonArch = "",
            supportTier = "unsupported",
            chipSupportState = CHIP_SUPPORT_UNSUPPORTED,
            unsupportedReason = UNSUPPORTED_REASON_V69_NO_W4A16,
            recommendedPackFilename = "",
            downloadUrl = "$MODEL_GUIDE_BASE_URL?chip=v69",
            installedPackCount = installedPackCount,
            engineReady = engineReady,
        )
    }

    if (nonQcomRule != null) {
        val chipParam = if (nonQcomRule.vendor == "mediatek") "mt6991" else "other"
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = fallbackDisplaySocCode(cleanSocModel, cleanHardware, cleanBoard),
            chipNameZh = "",
            chipNameEn = "",
            vendor = nonQcomRule.vendor,
            targetTag = "unknown",
            hexagonArch = "",
            supportTier = "unsupported",
            chipSupportState = CHIP_SUPPORT_UNSUPPORTED,
            unsupportedReason = nonQcomRule.unsupportedReason,
            recommendedPackFilename = "",
            downloadUrl = "$MODEL_GUIDE_BASE_URL?chip=$chipParam",
            installedPackCount = installedPackCount,
            engineReady = engineReady,
        )
    }

    return DeviceModelGuideInfo(
        socModel = cleanSocModel,
        hardware = cleanHardware,
        board = cleanBoard,
        displaySocCode = fallbackDisplaySocCode(cleanSocModel, cleanHardware, cleanBoard),
        chipNameZh = "",
        chipNameEn = "",
        vendor = if (hasQcomVendor) "qualcomm" else "",
        targetTag = "unknown",
        hexagonArch = "",
        supportTier = "unknown",
        chipSupportState = CHIP_SUPPORT_NEEDS_ADAPTATION,
        unsupportedReason = "",
        recommendedPackFilename = "",
        downloadUrl = MODEL_GUIDE_OTHER_URL,
        installedPackCount = installedPackCount,
        engineReady = engineReady,
    )
}

object DeviceModelGuide {
    private fun readSysfsSocId(): Int? = try {
        val file = File("/sys/devices/soc0/soc_id")
        if (file.isFile && file.canRead()) {
            file.readText().trim().toIntOrNull()
        } else {
            null
        }
    } catch (_: Exception) {
        null
    }

    internal fun hardware(): DeviceModelGuideInfo {
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL
        } else {
            ""
        }
        return resolveDeviceModelGuideInfo(
            socModel = socModel,
            hardware = Build.HARDWARE,
            board = Build.BOARD,
            sysfsSocId = readSysfsSocId(),
        )
    }

    @Suppress("DEPRECATION")
    internal fun appVersionCode(context: Context): Long = try {
        val appCtx = context.applicationContext
        val pm = appCtx.packageManager
        val pkg = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            pm.getPackageInfo(
                appCtx.packageName,
                android.content.pm.PackageManager.PackageInfoFlags.of(0L),
            )
        } else {
            pm.getPackageInfo(appCtx.packageName, 0)
        }
        pkg.longVersionCode.takeIf { it > 0L } ?: BuildConfig.VERSION_CODE.toLong()
    } catch (_: Exception) {
        BuildConfig.VERSION_CODE.toLong().coerceAtLeast(0L)
    }

    fun collect(context: Context): DeviceModelGuideInfo {
        val appCtx = context.applicationContext
        val hw = hardware()
        val verCode = appVersionCode(appCtx)
        val installedPacks = try {
            BbpackInstaller.listInstalledPacks(
                modelsDir = File(appCtx.filesDir, "models"),
                boundaryDir = appCtx.filesDir,
                trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                currentAppVersionCode = verCode,
                deviceHexagonArch = hw.hexagonArch,
            ).size
        } catch (_: Exception) {
            0
        }
        return hw.copy(
            installedPackCount = installedPacks,
            engineReady = EngineBridge.isInitialized(),
            appVersionCode = verCode,
        )
    }
}
