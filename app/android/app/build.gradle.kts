import java.io.File
import java.io.FileInputStream
import java.util.Properties

plugins {
    id("com.android.application")
    id("dev.flutter.flutter-gradle-plugin")
}

val keystorePropertiesFile = rootProject.file("key.properties")
val keystoreProperties = Properties()
val hasReleaseKeystore = keystorePropertiesFile.exists()
if (hasReleaseKeystore) {
    FileInputStream(keystorePropertiesFile).use { keystoreProperties.load(it) }
}

android {
    namespace = "io.bellbird.tts"
    compileSdk = 35

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        aidl = true
    }

    defaultConfig {
        applicationId = "io.bellbird.tts"
        minSdk = 28
        targetSdk = 35
        versionCode = flutter.versionCode
        versionName = flutter.versionName

        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildFeatures {
        buildConfig = true
    }

    androidResources {
        // Keep top-level .qtts uncompressed for zero-copy AssetManager.openFd() mmap.
        // Precompiled NPU graphs (.onnx/.bin) and optional bundled prosody assets (.qtts.bin)
        // are copied to app-private storage via stream I/O with SHA-256 checks, so allowing
        // APK Deflate compression saves ~266-310 MiB per Full-NPU APK with zero runtime cost.
        noCompress += listOf("qtts")
    }

    packaging {
        jniLibs {
            // Pure CPU builds default to uncompressed 16KB page-aligned in APK; variant-aware
            // `androidComponents.onVariants` below enables `useLegacyPackaging` per variant when
            // that variant's resolved JNI sources bundle any `libvoice_plugin_<backend>.so`.
            useLegacyPackaging = false
        }
    }

    signingConfigs {
        if (hasReleaseKeystore) {
            create("release") {
                val storeFilePath = keystoreProperties.getProperty("storeFile")
                    ?: error("storeFile missing in key.properties")
                storeFile = File(storeFilePath).let { candidate ->
                    if (candidate.isAbsolute) candidate else rootProject.file(storeFilePath)
                }
                storePassword = keystoreProperties.getProperty("storePassword")
                    ?: error("storePassword missing in key.properties")
                keyAlias = keystoreProperties.getProperty("keyAlias")
                    ?: error("keyAlias missing in key.properties")
                keyPassword = keystoreProperties.getProperty("keyPassword")
                    ?: error("keyPassword missing in key.properties")
            }
        }
    }

    buildTypes {
        release {
            signingConfig = if (hasReleaseKeystore) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

androidComponents {
    beforeVariants(selector().withBuildType("release")) { variantBuilder ->
        variantBuilder.hostTests[com.android.build.api.variant.HostTestBuilder.UNIT_TEST_TYPE]?.enable = true
    }

    onVariants { variant ->
        val sourceSetNames = buildSet {
            add("main")
            variant.buildType?.let(::add)
            add(variant.name)
            variant.productFlavors.forEach { (_, flavor) -> add(flavor) }
        }
        val jniDirs = buildList {
            for (name in sourceSetNames) {
                android.sourceSets.findByName(name)?.jniLibs?.srcDirs?.let(::addAll)
            }
            variant.sources.jniLibs?.static?.orNull?.forEach { list ->
                list.forEach { dir -> add(dir.asFile) }
            }
        }.distinct()
        val backendRegex = Regex("^libvoice_plugin_([a-z0-9_]{1,23})\\.so$")
        val idRegex = Regex("^[a-z0-9_]{1,23}$")
        // Allow explicit variant declaration for AAR-contributed or task-generated plugin `.so`s
        // (e.g. `-Pbellbird.accelBackends=qnn,litert`) so `useLegacyPackaging` is enabled before packaging.
        val declaredBackends = (project.findProperty("bellbird.accelBackends") as? String)
            ?.split(',')
            ?.map { it.trim() }
            ?.filter { idRegex.matches(it) }
            .orEmpty()
        val staticBackends = jniDirs
            .map { File(it, "arm64-v8a") }
            .filter { it.isDirectory }
            .flatMap { dir ->
                dir.listFiles()?.toList().orEmpty()
            }
            .mapNotNull { f ->
                if (!f.isFile) null else backendRegex.matchEntire(f.name)?.groupValues?.get(1)
            }
        val variantBackends = (staticBackends + declaredBackends).distinct().sorted()
        val legacyExtractEnabled = variantBackends.isNotEmpty()

        variant.packaging.jniLibs.useLegacyPackaging.set(legacyExtractEnabled)
        variant.buildConfigFields?.put(
            "PACKAGED_ACCEL_BACKENDS",
            com.android.build.api.variant.BuildConfigField(
                "String",
                "\"${variantBackends.joinToString(",")}\"",
                "Variant-resolved packaged accelerator plugin backend IDs",
            ),
        )
        val defaultBbpackPubKeys = "d80cfa1a9ab709d658684f760ce4f8f6e7af8290a0c9e247fe79762d6385e5ca,aa95eedad4b35b622122ca8b5d03d6d09139485ed58684a45641e08af3986885"
        val configuredBbpackPubKeys = (project.findProperty("bellbird.bbpackPubKeys") as? String)
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
            ?: defaultBbpackPubKeys
        val safeBbpackPubKeys = configuredBbpackPubKeys
            .split(',')
            .map { it.trim().lowercase() }
            .filter { Regex("^[0-9a-f]{64}$").matches(it) }
            .distinct()
            .joinToString(",")
        variant.buildConfigFields?.put(
            "BBPACK_TRUSTED_PUBLIC_KEYS",
            com.android.build.api.variant.BuildConfigField(
                "String",
                "\"$safeBbpackPubKeys\"",
                "Comma-separated trusted Ed25519 public key hex strings for .bbpack NPU verification",
            ),
        )

        // Post-merge verification: register expected backend set & legacy-packaging flag as
        // explicit Gradle task inputs so changing `-Pbellbird.accelBackends` NEVER hits a stale
        // UP-TO-DATE / FROM-CACHE skip!
        val capName = variant.name.replaceFirstChar { it.uppercaseChar() }
        val expectedSet = variantBackends.toSet()
        val expectedProp = variantBackends.joinToString(",")
        afterEvaluate {
            tasks.matching { it.name == "merge${capName}NativeLibs" }.configureEach {
                inputs.property("bellbirdExpectedAccelBackends", expectedProp)
                inputs.property("bellbirdLegacyNativePackaging", legacyExtractEnabled)
                doLast {
                    val discovered = mutableSetOf<String>()
                    outputs.files.asFileTree.matching {
                        include("**/arm64-v8a/libvoice_plugin_*.so")
                    }.files.forEach { f ->
                        backendRegex.matchEntire(f.name)?.groupValues?.get(1)?.let(discovered::add)
                    }
                    val missing = discovered - expectedSet
                    if (missing.isNotEmpty() || (discovered.isNotEmpty() && !legacyExtractEnabled)) {
                        throw GradleException(
                            "Merged native libs for variant '${variant.name}' contain accelerator " +
                                "plugin(s) $discovered (from AAR or generated task) not declared in " +
                                "PACKAGED_ACCEL_BACKENDS=$expectedSet (useLegacyPackaging=$legacyExtractEnabled). " +
                                "Pass -Pbellbird.accelBackends=${discovered.sorted().joinToString(",")} " +
                                "or place plugins under jniLibs/arm64-v8a/ so they are extracted cleanly.",
                        )
                    }
                }
            }
        }
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
}

flutter {
    source = "../.."
}
