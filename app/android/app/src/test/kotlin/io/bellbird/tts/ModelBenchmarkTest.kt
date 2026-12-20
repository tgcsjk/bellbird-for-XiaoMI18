package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelBenchmarkTest {
    @Test
    fun computeRealTimeFactorHandlesValidAndInvalidInputs() {
        assertEquals(0.625, computeRealTimeFactor(3125.0, 5000.0)!!, 1e-9)
        assertEquals(1.0, computeRealTimeFactor(5000.0, 5000.0)!!, 1e-9)
        assertEquals(1.25, computeRealTimeFactor(6250.0, 5000.0)!!, 1e-9)

        assertNull(computeRealTimeFactor(null, 5000.0))
        assertNull(computeRealTimeFactor(0.0, 5000.0))
        assertNull(computeRealTimeFactor(-10.0, 5000.0))
        assertNull(computeRealTimeFactor(Double.NaN, 5000.0))
        assertNull(computeRealTimeFactor(Double.POSITIVE_INFINITY, 5000.0))
        assertNull(computeRealTimeFactor(1000.0, 0.0))
        assertNull(computeRealTimeFactor(1000.0, -500.0))
        assertNull(computeRealTimeFactor(1000.0, Double.NaN))
        assertNull(computeRealTimeFactor(1000.0, Double.NEGATIVE_INFINITY))
    }

    private fun testObservation(totalMs: Double?, auditMs: Double = 122.0) = Observation(
        ops = emptyList(),
        anchorMs = 1.0, prefillMs = 210.0, lmMs = 180.0, ditMs = 540.0, vaeMs = 340.0,
        patches = 40L, eos = true, limit = false,
        peak = 2.8, tailPeak = 1.2, latentBad = 0L,
        anchor = Anchor.BUNDLED, anchorPatches = 32L, anchorDb = -21.2, anchorJumps = 0L,
        anchorHealthy = true, style = false, speed = 100, scaler = false,
        boundary = 0L, totalMs = totalMs, auditMs = auditMs,
        firstPatchMs = 231.5, firstEmitMs = 254.0, setupMs = 3.0, anchorFailed = false,
    )

    private fun testStream(observation: Observation?, elapsedMs: Double? = 4200.0, audioMs: Double = 5000.0) =
        StreamFacts(
            route = Route.SELF_CHECK,
            first = true,
            outcome = Outcome.DONE,
            firstPcmMs = 310L,
            underruns = null,
            health = null,
            observation = observation,
            audioMs = audioMs,
            elapsedMs = elapsedMs,
        )

    @Test
    fun benchmarkDurationMsPrefersValidObservationTotalMs() {
        val check = testStream(observation = testObservation(totalMs = 3125.0, auditMs = 1075.0), elapsedMs = 4200.0)
        assertEquals(3125.0, benchmarkDurationMs(check)!!, 1e-9)
        assertEquals(0.625, computeRealTimeFactor(benchmarkDurationMs(check), check.audioMs)!!, 1e-9)
    }

    @Test
    fun benchmarkDurationMsFallsBackWhenObservationOrTotalMsMissingOrInvalid() {
        assertNull(benchmarkDurationMs(null))
        assertEquals(4200.0, benchmarkDurationMs(testStream(observation = null, elapsedMs = 4200.0))!!, 1e-9)
        for (invalid in listOf(null, 0.0, -1.0, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)) {
            val check = testStream(observation = testObservation(totalMs = invalid), elapsedMs = 4200.0)
            assertEquals("Expected fallback for totalMs=$invalid", 4200.0, benchmarkDurationMs(check)!!, 1e-9)
        }
        assertNull(benchmarkDurationMs(testStream(observation = testObservation(totalMs = null), elapsedMs = null)))
    }

    @Test
    fun benchmarkRecordKeyUsesSourcePrefixWithFallback() {
        assertEquals(
            "private_files:voxcpm2.qtts",
            VoicePreferences.benchmarkRecordKey("private_files", "voxcpm2.qtts"),
        )
        assertEquals(
            "voxcpm2.qtts",
            VoicePreferences.benchmarkRecordKey("", "voxcpm2.qtts"),
        )
        assertEquals(
            "voxcpm2.qtts",
            VoicePreferences.benchmarkRecordKey("   ", "  voxcpm2.qtts  "),
        )
    }

    @Test
    fun encodeAndDecodeRoundTripsRecordsAndPreservesNullHtpActive() {
        val input = linkedMapOf<String, Map<String, Any?>>(
            "private_files:a.qtts" to linkedMapOf(
                "modelKey" to "private_files:a.qtts",
                "modelName" to "a.qtts",
                "modelSourceKey" to "private_files",
                "rtf" to 0.625,
                "firstPcmMs" to 420L,
                "htpActive" to true,
                "chipCode" to "SM8750",
                "hexagonArch" to "v79",
                "testedAtMs" to 1700000000100L,
            ),
            "companion_pack:b.qtts" to linkedMapOf(
                "modelKey" to "companion_pack:b.qtts",
                "modelName" to "b.qtts",
                "modelSourceKey" to "companion_pack",
                "rtf" to 0.912,
                "firstPcmMs" to null,
                "htpActive" to null,
                "chipCode" to "SM8650",
                "hexagonArch" to "v75",
                "testedAtMs" to 1700000000200L,
            ),
            "cpu_only.qtts" to linkedMapOf(
                "modelKey" to "cpu_only.qtts",
                "modelName" to "cpu_only.qtts",
                "modelSourceKey" to "",
                "rtf" to 1.48,
                "firstPcmMs" to 880L,
                "htpActive" to false,
                "chipCode" to "SM8450",
                "hexagonArch" to "v69",
                "testedAtMs" to 1700000000050L,
            ),
        )

        val json = VoicePreferences.encodeBenchmarkRecordsJson(input)
        val decoded = VoicePreferences.decodeBenchmarkRecordsJson(json)
        assertEquals(3, decoded.size)

        val a = decoded["private_files:a.qtts"]!!
        assertEquals("a.qtts", a["modelName"])
        assertEquals("private_files", a["modelSourceKey"])
        assertEquals(0.625, a["rtf"] as Double, 1e-9)
        assertEquals(420L, a["firstPcmMs"])
        assertEquals(true, a["htpActive"])
        assertEquals("SM8750", a["chipCode"])
        assertEquals("v79", a["hexagonArch"])
        assertEquals(1700000000100L, a["testedAtMs"])

        val b = decoded["companion_pack:b.qtts"]!!
        assertTrue(b.containsKey("htpActive"))
        assertNull(b["htpActive"])
        assertNull(b["firstPcmMs"])

        val c = decoded["cpu_only.qtts"]!!
        assertEquals(false, c["htpActive"])
    }

    @Test
    fun decodeRejectsMalformedAndNonFiniteEntries() {
        val raw = """
            [
              {"modelName":"","rtf":0.5,"testedAtMs":100},
              {"modelName":"bad_nan.qtts","rtf":"NaN","testedAtMs":100},
              {"modelName":"bad_inf.qtts","rtf":"Infinity","testedAtMs":100},
              {"modelName":"bad_zero.qtts","rtf":0,"testedAtMs":100},
              {"modelName":"bad_neg.qtts","rtf":-0.2,"testedAtMs":100},
              {"modelName":"bad_htp.qtts","rtf":0.5,"htpActive":"false","testedAtMs":100},
              {"modelName":"bad_ttfa.qtts","rtf":0.5,"firstPcmMs":-1,"testedAtMs":100},
              {"modelKey":"companion_pack:mismatch.qtts","modelName":"mismatch.qtts","modelSourceKey":"private_files","rtf":0.5,"testedAtMs":100},
              {"modelKey":"other.qtts","modelName":"mismatch2.qtts","modelSourceKey":"","rtf":0.5,"testedAtMs":100},
              {"modelName":"good.qtts","modelSourceKey":"private_files","rtf":0.75,"firstPcmMs":300,"htpActive":null,"chipCode":"SM8750","hexagonArch":"v79","testedAtMs":200}
            ]
        """.trimIndent()
        val decoded = VoicePreferences.decodeBenchmarkRecordsJson(raw)
        assertEquals(1, decoded.size)
        assertTrue(decoded.containsKey("private_files:good.qtts"))
        assertFalse(decoded.containsKey("companion_pack:mismatch.qtts"))
        assertFalse(decoded.containsKey("private_files:mismatch.qtts"))
        assertFalse(decoded.containsKey("other.qtts"))
        assertNull(decoded["private_files:good.qtts"]!!["htpActive"])

        assertTrue(VoicePreferences.decodeBenchmarkRecordsJson("{not json").isEmpty())
        assertTrue(VoicePreferences.decodeBenchmarkRecordsJson(null).isEmpty())
        assertTrue(VoicePreferences.decodeBenchmarkRecordsJson("").isEmpty())
    }

    @Test
    fun encodeAndDecodeEnforces32EntryCapByEvictingOldest() {
        val many = linkedMapOf<String, Map<String, Any?>>()
        for (i in 1..40) {
            val key = "private_files:m$i.qtts"
            many[key] = linkedMapOf(
                "modelKey" to key,
                "modelName" to "m$i.qtts",
                "modelSourceKey" to "private_files",
                "rtf" to 0.5 + i * 0.01,
                "firstPcmMs" to (200L + i),
                "htpActive" to true,
                "chipCode" to "SM8750",
                "hexagonArch" to "v79",
                "testedAtMs" to (1000L + i),
            )
        }

        val json = VoicePreferences.encodeBenchmarkRecordsJson(many)
        val decoded = VoicePreferences.decodeBenchmarkRecordsJson(json)
        assertEquals(VoicePreferences.MAX_MODEL_BENCHMARKS, decoded.size)
        assertFalse(decoded.containsKey("private_files:m1.qtts"))
        assertFalse(decoded.containsKey("private_files:m8.qtts"))
        assertTrue(decoded.containsKey("private_files:m9.qtts"))
        assertTrue(decoded.containsKey("private_files:m40.qtts"))
    }

    @Test
    fun filterBenchmarkRecordsForRemovalPurgesExactQttsOrWholePackId() {
        val records = linkedMapOf<String, Map<String, Any?>>(
            "private_files:alpha.qtts" to linkedMapOf("modelSourceKey" to "private_files", "modelName" to "alpha.qtts"),
            "private_files:beta.qtts" to linkedMapOf("modelSourceKey" to "private_files", "modelName" to "beta.qtts"),
            "bbpack:vox_v79:hash1:model.qtts" to linkedMapOf("modelSourceKey" to "bbpack:vox_v79:hash1", "modelName" to "model.qtts"),
            "bbpack:vox_v79:hash2:model.qtts" to linkedMapOf("modelSourceKey" to "bbpack:vox_v79:hash2", "modelName" to "model.qtts"),
            "bbpack:vox_v75:hash3:model.qtts" to linkedMapOf("modelSourceKey" to "bbpack:vox_v75:hash3", "modelName" to "model.qtts"),
        )

        val afterDeleteQtts = VoicePreferences.filterBenchmarkRecordsForRemoval(
            records = records,
            modelSourceKey = "private_files",
            modelName = "alpha.qtts",
        )
        assertFalse(afterDeleteQtts.containsKey("private_files:alpha.qtts"))
        assertTrue(afterDeleteQtts.containsKey("private_files:beta.qtts"))
        assertEquals(4, afterDeleteQtts.size)

        val afterDeletePack = VoicePreferences.filterBenchmarkRecordsForRemoval(
            records = records,
            packId = "vox_v79",
        )
        assertFalse(afterDeletePack.containsKey("bbpack:vox_v79:hash1:model.qtts"))
        assertFalse(afterDeletePack.containsKey("bbpack:vox_v79:hash2:model.qtts"))
        assertTrue(afterDeletePack.containsKey("bbpack:vox_v75:hash3:model.qtts"))
        assertTrue(afterDeletePack.containsKey("private_files:alpha.qtts"))
        assertEquals(3, afterDeletePack.size)
    }

    @Test
    fun isBenchmarkTargetStillInstalledGuardsAgainstDeletedOrSwappedModels() {
        val root = java.nio.file.Files.createTempDirectory("bellbird_bench_guard_").toFile()
        try {
            val modelsDir = java.io.File(root, "models").apply { mkdirs() }
            val qtts1 = ByteArray(128).also { buf ->
                "QTTS0001".toByteArray(Charsets.US_ASCII).copyInto(buf, 0)
                buf[16] = 0x11
            }
            val qtts = java.io.File(modelsDir, "local.qtts").apply { writeBytes(qtts1) }
            val stamp1 = BbpackInstaller.computeLocalQttsStamp(qtts)!!

            assertTrue(
                isBenchmarkTargetStillInstalled(
                    modelsDir = modelsDir,
                    boundaryDir = root,
                    modelSourceKey = "private_files",
                    modelName = "local.qtts",
                    trustedPublicKeys = emptyList(),
                    currentAppVersionCode = 1L,
                    deviceHexagonArch = "v79",
                    expectedLocalFileStamp = stamp1,
                ),
            )
            // Missing/empty file stamp MUST fail closed.
            assertFalse(
                isBenchmarkTargetStillInstalled(
                    modelsDir = modelsDir,
                    boundaryDir = root,
                    modelSourceKey = "private_files",
                    modelName = "local.qtts",
                    trustedPublicKeys = emptyList(),
                    currentAppVersionCode = 1L,
                    deviceHexagonArch = "v79",
                    expectedLocalFileStamp = "",
                ),
            )
            // Overwriting same-named bare .qtts with different content MUST fail the guard.
            val qtts2 = ByteArray(128).also { buf ->
                "QTTS0001".toByteArray(Charsets.US_ASCII).copyInto(buf, 0)
                buf[16] = 0x22
            }
            qtts.writeBytes(qtts2)
            assertFalse(
                isBenchmarkTargetStillInstalled(
                    modelsDir = modelsDir,
                    boundaryDir = root,
                    modelSourceKey = "private_files",
                    modelName = "local.qtts",
                    trustedPublicKeys = emptyList(),
                    currentAppVersionCode = 1L,
                    deviceHexagonArch = "v79",
                    expectedLocalFileStamp = stamp1,
                ),
            )
            qtts.delete()
            assertFalse(
                isBenchmarkTargetStillInstalled(
                    modelsDir = modelsDir,
                    boundaryDir = root,
                    modelSourceKey = "private_files",
                    modelName = "local.qtts",
                    trustedPublicKeys = emptyList(),
                    currentAppVersionCode = 1L,
                    deviceHexagonArch = "v79",
                ),
            )
            assertFalse(
                isBenchmarkTargetStillInstalled(
                    modelsDir = modelsDir,
                    boundaryDir = root,
                    modelSourceKey = "bbpack:vox_v79:0123456789ab",
                    modelName = "model.qtts",
                    trustedPublicKeys = emptyList(),
                    currentAppVersionCode = 1L,
                    deviceHexagonArch = "v79",
                ),
            )
        } finally {
            root.deleteRecursively()
        }
    }
}
