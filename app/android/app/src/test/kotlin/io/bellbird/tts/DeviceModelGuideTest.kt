package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

private data class RegistryHexagonArch(
    val arch: Int,
    val targetTag: String,
    val nativeW4a16: Boolean,
)

private data class RegistrySocEntry(
    val id: String,
    val vendor: String,
    val modelTokens: List<String>,
    val socIds: List<Int>,
    val targetTag: String,
    val hexagonArch: Int,
    val status: String,
)

private fun findSocRegistryToml(): File {
    var dir: File? = File(".").canonicalFile
    repeat(6) {
        val candidate = File(dir, "crates/voice-hal/soc_registry.toml")
        if (candidate.isFile) return candidate
        dir = dir?.parentFile
    }
    error("Could not locate crates/voice-hal/soc_registry.toml from project root")
}

private fun parseQuotedString(raw: String): String =
    raw.trim().removeSurrounding("\"")

private fun parseStringList(raw: String): List<String> {
    val inner = raw.trim().removePrefix("[").removeSuffix("]").trim()
    if (inner.isEmpty()) return emptyList()
    return inner.split(",").map { parseQuotedString(it) }
}

private fun parseIntList(raw: String): List<Int> {
    val inner = raw.trim().removePrefix("[").removeSuffix("]").trim()
    if (inner.isEmpty()) return emptyList()
    return inner.split(",").map { it.trim().toInt() }
}

private fun parseSocRegistry(file: File): Pair<Map<Int, RegistryHexagonArch>, List<RegistrySocEntry>> {
    val arches = mutableMapOf<Int, RegistryHexagonArch>()
    val socs = mutableListOf<RegistrySocEntry>()
    var section = ""
    val fields = mutableMapOf<String, String>()

    fun flush() {
        when (section) {
            "hexagon_arch" -> {
                val arch = fields.getValue("arch").toInt()
                arches[arch] = RegistryHexagonArch(
                    arch = arch,
                    targetTag = parseQuotedString(fields.getValue("target_tag")),
                    nativeW4a16 = fields.getValue("native_w4a16").trim().toBooleanStrict(),
                )
            }
            "soc" -> {
                socs.add(
                    RegistrySocEntry(
                        id = parseQuotedString(fields.getValue("id")),
                        vendor = parseQuotedString(fields.getValue("vendor")),
                        modelTokens = parseStringList(fields.getValue("model_tokens")),
                        socIds = parseIntList(fields.getValue("soc_ids")),
                        targetTag = parseQuotedString(fields.getValue("target_tag")),
                        hexagonArch = fields.getValue("hexagon_arch").trim().toInt(),
                        status = parseQuotedString(fields.getValue("status")),
                    ),
                )
            }
        }
        fields.clear()
    }

    for (rawLine in file.readLines()) {
        val line = rawLine.substringBefore('#').trim()
        if (line.isEmpty()) continue
        if (line.startsWith("[[") && line.endsWith("]]")) {
            flush()
            section = line.removePrefix("[[").removeSuffix("]]").trim()
            continue
        }
        val eq = line.indexOf('=')
        if (eq > 0 && section.isNotEmpty()) {
            val key = line.substring(0, eq).trim()
            val value = line.substring(eq + 1).trim()
            fields[key] = value
        }
    }
    flush()
    return arches to socs
}

class DeviceModelGuideTest {

    @Test
    fun socGuideSpecsMatchSocRegistryTomlStrictly() {
        val (arches, registrySocs) = parseSocRegistry(findSocRegistryToml())
        assertTrue("Expected hexagon_arch entries in soc_registry.toml", arches.isNotEmpty())
        assertTrue("Expected soc entries in soc_registry.toml", registrySocs.isNotEmpty())

        val specById = SOC_GUIDE_SPECS.associateBy { it.canonicalCode.lowercase() }
        val registryById = registrySocs.associateBy { it.id.lowercase() }

        assertEquals(
            "SOC_GUIDE_SPECS must contain the exact same [[soc]] ids as soc_registry.toml",
            registryById.keys,
            specById.keys,
        )
        assertEquals("SOC_GUIDE_SPECS must not contain duplicate canonicalCode entries", SOC_GUIDE_SPECS.size, specById.size)

        val seenSocIds = mutableSetOf<Int>()
        for (entry in registrySocs) {
            val spec = specById.getValue(entry.id.lowercase())
            assertEquals("vendor mismatch for ${entry.id}", entry.vendor, spec.vendor)
            assertEquals(
                "model_tokens mismatch for ${entry.id}",
                entry.modelTokens.toSet(),
                spec.modelPrefixes.toSet(),
            )
            assertEquals(
                "soc_ids mismatch for ${entry.id}",
                entry.socIds.toSet(),
                spec.socIds.keys,
            )
            for (sid in spec.socIds.keys) {
                assertTrue("Duplicate numeric soc_id $sid in SOC_GUIDE_SPECS", seenSocIds.add(sid))
            }
            assertEquals("target_tag mismatch for ${entry.id}", entry.targetTag, spec.targetTag)
            val expectedHexArch = if (entry.hexagonArch > 0) "v${entry.hexagonArch}" else ""
            assertEquals("hexagon_arch mismatch for ${entry.id}", expectedHexArch, spec.hexagonArch)
            assertEquals("status/supportTier mismatch for ${entry.id}", entry.status, spec.supportTier)

            // Verify support classification and deep-link URL for EVERY token and EVERY soc_id independently.
            val archSpec = if (entry.hexagonArch > 0) arches.getValue(entry.hexagonArch) else null
            val expectedState = when {
                entry.vendor == "qualcomm" &&
                    archSpec?.nativeW4a16 == true &&
                    entry.status in setOf("verified", "compat") -> CHIP_SUPPORT_SUPPORTED
                entry.vendor == "qualcomm" && archSpec?.nativeW4a16 == false ->
                    CHIP_SUPPORT_UNSUPPORTED
                entry.vendor != "qualcomm" -> CHIP_SUPPORT_UNSUPPORTED
                else -> CHIP_SUPPORT_NEEDS_ADAPTATION
            }
            val expectedChipParam = when {
                entry.vendor == "mediatek" -> entry.id.lowercase()
                entry.vendor == "qualcomm" &&
                    (entry.status in setOf("verified", "compat") || expectedHexArch == "v69") -> expectedHexArch
                else -> "other"
            }
            val expectedUrl = "$MODEL_GUIDE_BASE_URL?chip=$expectedChipParam"
            assertEquals("downloadUrl mismatch for ${entry.id}", expectedUrl, spec.downloadUrl)

            for (token in entry.modelTokens) {
                val info = resolveDeviceModelGuideInfo(
                    socModel = token,
                    hardware = if (entry.vendor == "qualcomm") "qcom" else "",
                    board = "",
                    sysfsSocId = null,
                )
                assertEquals("chipSupportState mismatch for ${entry.id} ($token)", expectedState, info.chipSupportState)
                assertEquals("targetTag mismatch for ${entry.id} ($token)", entry.targetTag, info.targetTag)
                assertEquals("downloadUrl mismatch for ${entry.id} ($token)", expectedUrl, info.downloadUrl)
            }
            for (sid in entry.socIds) {
                val info = resolveDeviceModelGuideInfo(
                    socModel = "",
                    hardware = "qcom",
                    board = "",
                    sysfsSocId = sid,
                )
                assertEquals("chipSupportState mismatch for ${entry.id} (soc_id=$sid)", expectedState, info.chipSupportState)
                assertEquals("targetTag mismatch for ${entry.id} (soc_id=$sid)", entry.targetTag, info.targetTag)
            }
        }
    }

    @Test
    fun xiaomi18MatchesV85ButDoesNotAcceptGen5Identity() {
        val device = resolveDeviceModelGuideInfo(
            socModel = "SM8950",
            hardware = "qcom",
            board = "art",
            sysfsSocId = 735,
        )
        assertEquals("SM8950", device.displaySocCode)
        assertEquals("qnn:v85", device.targetTag)
        assertEquals("v85", device.hexagonArch)
        assertEquals(Target.V85, Target.fromTag(device.targetTag))
        assertEquals("verified", device.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, device.chipSupportState)
        assertEquals("", device.recommendedPackFilename)
        val conflict = resolveDeviceModelGuideInfo(
            socModel = "SM8950", hardware = "qcom", board = "art", sysfsSocId = 660,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, conflict.chipSupportState)
    }

    @Test
    fun crossSignalConflictAndNumericOnlyFailClosed() {
        // Non-Qualcomm token + stray Qualcomm soc_id MUST NOT promote to supported SM8750.
        val mtkConflict = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "mt6991",
            board = "mt6991",
            sysfsSocId = 618,
        )
        assertEquals("mediatek", mtkConflict.vendor)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, mtkConflict.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED, mtkConflict.unsupportedReason)

        // Qualcomm detect_only token + different Qualcomm soc_id MUST NOT promote to supported SM8550.
        val qcomConflict = resolveDeviceModelGuideInfo(
            socModel = "SM8635",
            hardware = "qcom",
            board = "pineapple",
            sysfsSocId = 519,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, qcomConflict.chipSupportState)

        // Numeric soc_id alone with NO Qualcomm vendor evidence MUST NOT promote to supported.
        val numericOnly = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "",
            sysfsSocId = 618,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, numericOnly.chipSupportState)

        // Unknown Qualcomm SM9999 on a board containing gs101_dev MUST stay Qualcomm needs_adaptation, not Google.
        val qcomBoardNotGoogle = resolveDeviceModelGuideInfo(
            socModel = "SM9999",
            hardware = "qcom",
            board = "gs101_dev",
        )
        assertEquals("qualcomm", qcomBoardNotGoogle.vendor)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, qcomBoardNotGoogle.chipSupportState)

        // Contiguous Kirin / Exynos model strings MUST classify as unsupported non-Qualcomm.
        val kirin = resolveDeviceModelGuideInfo(socModel = "kirin9010", hardware = "", board = "")
        assertEquals("hisilicon", kirin.vendor)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, kirin.chipSupportState)
        val exynos = resolveDeviceModelGuideInfo(socModel = "Exynos2400", hardware = "", board = "")
        assertEquals("samsung", exynos.vendor)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, exynos.chipSupportState)
    }

    @Test
    fun resolvesSnapdragon8EliteVariantsToV79() {
        val exact = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "qcom",
            board = "sun",
            sysfsSocId = 618,
        )
        assertEquals("骁龙 8 至尊版", exact.chipNameZh)
        assertEquals("Snapdragon 8 Elite", exact.chipNameEn)
        assertEquals("qualcomm", exact.vendor)
        assertEquals("SM8750", exact.displaySocCode)
        assertEquals("qnn:v79", exact.targetTag)
        assertEquals("v79", exact.hexagonArch)
        assertEquals("verified", exact.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, exact.chipSupportState)
        assertEquals("", exact.unsupportedReason)
        assertEquals("", exact.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v79", exact.downloadUrl)

        val suffixed = resolveDeviceModelGuideInfo(
            socModel = "SM8750-AB",
            hardware = "qcom",
            board = "sun",
        )
        assertEquals("SM8750", suffixed.displaySocCode)
        assertEquals("qnn:v79", suffixed.targetTag)
        assertEquals(CHIP_SUPPORT_SUPPORTED, suffixed.chipSupportState)

        val pVariant = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "qcom",
            board = "sun",
            sysfsSocId = 639,
        )
        assertEquals("SM8750P", pVariant.displaySocCode)
        assertEquals("qnn:v79", pVariant.targetTag)
        assertEquals(CHIP_SUPPORT_SUPPORTED, pVariant.chipSupportState)
    }

    @Test
    fun resolvesSm8650QTabletVariantToV75() {
        val tablet = resolveDeviceModelGuideInfo(
            socModel = "SM8650Q",
            hardware = "qcom",
            board = "pineapple",
            sysfsSocId = 696,
        )
        assertEquals("骁龙 8 Gen 3", tablet.chipNameZh)
        assertEquals("Snapdragon 8 Gen 3", tablet.chipNameEn)
        assertEquals("qualcomm", tablet.vendor)
        assertEquals("SM8650Q", tablet.displaySocCode)
        assertEquals("qnn:v75", tablet.targetTag)
        assertEquals("v75", tablet.hexagonArch)
        assertEquals("compat", tablet.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, tablet.chipSupportState)
        assertEquals("", tablet.unsupportedReason)
        assertEquals("", tablet.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v75", tablet.downloadUrl)
    }

    @Test
    fun resolvesOtherSupportedFlagshipSocs() {
        val v81 = resolveDeviceModelGuideInfo(socModel = "SM8850", hardware = "qcom", board = "")
        assertEquals("qualcomm", v81.vendor)
        assertEquals("qnn:v81", v81.targetTag)
        assertEquals("v81", v81.hexagonArch)
        assertEquals("compat", v81.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, v81.chipSupportState)
        assertEquals("", v81.unsupportedReason)
        assertEquals("", v81.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v81", v81.downloadUrl)

        val v73 = resolveDeviceModelGuideInfo(socModel = "SM8550", hardware = "qcom", board = "")
        assertEquals("qualcomm", v73.vendor)
        assertEquals("qnn:v73", v73.targetTag)
        assertEquals("compat", v73.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, v73.chipSupportState)
        assertEquals("", v73.unsupportedReason)
        assertEquals("", v73.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v73", v73.downloadUrl)
    }

    @Test
    fun classifiesV69AndLegacyQualcommAsUnsupportedNoW4a16() {
        for (code in listOf("SM8475", "SM8450", "SM7475", "SM7550", "SM7635", "SM7450")) {
            val info = resolveDeviceModelGuideInfo(socModel = code, hardware = "qcom", board = "")
            assertEquals("vendor for $code", "qualcomm", info.vendor)
            assertEquals("targetTag for $code", "qnn:v69", info.targetTag)
            assertEquals("state for $code", CHIP_SUPPORT_UNSUPPORTED, info.chipSupportState)
            assertEquals("reason for $code", UNSUPPORTED_REASON_V69_NO_W4A16, info.unsupportedReason)
            assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v69", info.downloadUrl)
        }

        for (legacy in listOf("SM8350", "SM8250", "SM8150")) {
            val info = resolveDeviceModelGuideInfo(socModel = legacy, hardware = "qcom", board = "lahaina")
            assertEquals("vendor for $legacy", "qualcomm", info.vendor)
            assertEquals("display for $legacy", legacy, info.displaySocCode)
            assertEquals("state for $legacy", CHIP_SUPPORT_UNSUPPORTED, info.chipSupportState)
            assertEquals("reason for $legacy", UNSUPPORTED_REASON_V69_NO_W4A16, info.unsupportedReason)
            assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v69", info.downloadUrl)
        }
    }

    @Test
    fun classifiesMediaTekAndNonQualcommChipsAsUnsupported() {
        val mt6991 = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "mt6991",
            board = "mt6991",
        )
        assertEquals("mediatek", mt6991.vendor)
        assertEquals("vulkan:compute", mt6991.targetTag)
        assertEquals("", mt6991.hexagonArch)
        assertEquals("detect_only", mt6991.supportTier)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, mt6991.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED, mt6991.unsupportedReason)
        assertEquals("MT6991", mt6991.displaySocCode)
        assertEquals("天玑 9400+", mt6991.chipNameZh)
        assertEquals("Dimensity 9400+", mt6991.chipNameEn)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=mt6991", mt6991.downloadUrl)

        val mt6989 = resolveDeviceModelGuideInfo(
            socModel = "MT6989",
            hardware = "mt6989_evb",
            board = "mt6989",
        )
        assertEquals("mediatek", mt6989.vendor)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, mt6989.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED, mt6989.unsupportedReason)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=mt6991", mt6989.downloadUrl)

        val vendorCases = listOf(
            Triple("Kirin 9010", "kirin9010", "hisilicon"),
            Triple("HI6250", "hi6250", "hisilicon"),
            Triple("HI36A0", "hi36a0", "hisilicon"),
            Triple("Exynos 2400", "s5e9945", "samsung"),
            Triple("S5E9945", "exynos", "samsung"),
            Triple("Google Tensor G4", "tensor", "google"),
            Triple("GS401", "zumapro", "google"),
            Triple("UMS9620", "unisoc", "unisoc"),
            Triple("Xring O1", "xring", "xiaomi"),
        )
        for ((socModel, hw, expectedVendor) in vendorCases) {
            val info = resolveDeviceModelGuideInfo(socModel = socModel, hardware = hw, board = "")
            assertEquals("vendor for $socModel", expectedVendor, info.vendor)
            assertEquals("state for $socModel", CHIP_SUPPORT_UNSUPPORTED, info.chipSupportState)
            assertEquals("reason for $socModel", UNSUPPORTED_REASON_NON_QUALCOMM_NPU, info.unsupportedReason)
        }
    }

    @Test
    fun detectOnlyAndUnknownChipsRequireAdaptationAndNeverFalsePositiveVendor() {
        for (code in listOf("SM8635", "SM8735", "SM7675")) {
            val info = resolveDeviceModelGuideInfo(
                socModel = code,
                hardware = "qcom",
                board = "",
            )
            assertEquals("qualcomm", info.vendor)
            assertEquals("qnn:v73", info.targetTag)
            assertEquals("detect_only", info.supportTier)
            assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, info.chipSupportState)
            assertEquals("", info.unsupportedReason)
            assertEquals(MODEL_GUIDE_OTHER_URL, info.downloadUrl)
        }

        val unknownSm = resolveDeviceModelGuideInfo(
            socModel = "SM9999",
            hardware = "qcom",
            board = "pineapple_next",
        )
        assertEquals("qualcomm", unknownSm.vendor)
        assertEquals("unknown", unknownSm.targetTag)
        assertEquals("unknown", unknownSm.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, unknownSm.chipSupportState)
        assertEquals("", unknownSm.unsupportedReason)
        assertEquals("SM9999", unknownSm.displaySocCode)
        assertEquals(MODEL_GUIDE_OTHER_URL, unknownSm.downloadUrl)

        val emptyProps = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "qcom",
            board = "unknown",
        )
        assertEquals("qualcomm", emptyProps.vendor)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, emptyProps.chipSupportState)
        assertEquals("", emptyProps.unsupportedReason)
        assertEquals(MODEL_GUIDE_OTHER_URL, emptyProps.downloadUrl)

        // Ensure strict word boundaries don't false-positive Qualcomm-like or arbitrary strings.
        val nonVendorWord = resolveDeviceModelGuideInfo(
            socModel = "SM9000",
            hardware = "tension_board",
            board = "shing_dev",
        )
        assertEquals("qualcomm", nonVendorWord.vendor)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, nonVendorWord.chipSupportState)

        // Cross-field vendor conflict (SM8750 + hardware=mt6991) MUST fail-closed.
        val crossVendorConflict = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "mt6991",
            board = "sun",
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, crossVendorConflict.chipSupportState)
    }

    @Test
    fun toMapExposesNewReadOnlyChipClassificationFields() {
        val map = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "mt6991",
            board = "mt6991",
        ).toMap()
        assertEquals("mediatek", map["vendor"])
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, map["chipSupportState"])
        assertEquals(UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED, map["unsupportedReason"])
    }

    @Test
    fun sysfsConflictOverridesSpoofedFlagshipToken() {
        val conflicted = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "qcom",
            board = "",
            sysfsSocId = 636, // SM7635 (detect_only, v69 -> unsupported)
        )
        assertEquals("SM7635", conflicted.displaySocCode)
        assertEquals("detect_only", conflicted.supportTier)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, conflicted.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_V69_NO_W4A16, conflicted.unsupportedReason)
        assertEquals("", conflicted.recommendedPackFilename)
    }

    @Test
    fun externalUrlAllowlistPermitsOnlyBellbirdHttpsUrls() {
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v81"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v79"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v75"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v73"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v69"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=mt6991"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=other"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/"))
        assertTrue(isAllowedExternalUrl("https://github.com/keanji-x/bellbird/releases"))
        assertTrue(isAllowedExternalUrl("HTTPS://KEANJI-X.GITHUB.IO/bellbird/download.html"))

        // Reject insecure schemes, non-allowlisted hosts, userinfo, traversal, whitespace.
        assertFalse(isAllowedExternalUrl(null))
        assertFalse(isAllowedExternalUrl(""))
        assertFalse(isAllowedExternalUrl("http://keanji-x.github.io/bellbird/download.html"))
        assertFalse(isAllowedExternalUrl("file:///etc/passwd"))
        assertFalse(isAllowedExternalUrl("javascript:alert(1)"))
        assertFalse(isAllowedExternalUrl("intent://keanji-x.github.io/bellbird"))
        assertFalse(isAllowedExternalUrl("https://evil.example.com/bellbird/download.html"))
        assertFalse(isAllowedExternalUrl("https://keanji-x.github.io.evil.com/bellbird/download.html"))
        assertFalse(isAllowedExternalUrl("https://keanji-x.github.io/other-repo/index.html"))
        assertFalse(isAllowedExternalUrl("https://github.com/other/bellbird/releases"))
        assertFalse(isAllowedExternalUrl("https://user@keanji-x.github.io/bellbird/download.html"))
        assertFalse(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/../other"))
        assertFalse(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html extra"))
    }
}
