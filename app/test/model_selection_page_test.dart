import 'dart:async';
import 'dart:io';

import 'package:bellbird/l10n/app_strings.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/models/model_benchmark.dart';
import 'package:bellbird/models/model_guide_info.dart';
import 'package:bellbird/models/voice_models.dart';
import 'package:bellbird/screens/model_selection_page.dart';
import 'package:bellbird/services/tts_platform_channel.dart';
import 'package:bellbird/theme/morandi_palettes.dart';
import 'package:bellbird/widgets/player_controls.dart';
import 'package:bellbird/widgets/voice_header.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

void main() {
  testWidgets(
    'Missing model launches full-screen v4 onboarding without header, dead controls, recommendation badges, or sample rates',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(
          ready: false,
          error: '未找到内置模型文件（.qtts）',
        ),
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      // Full-screen onboarding branch: zero VoiceHeader & zero dead PlayerControls.
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(find.byType(VoiceHeader), findsNothing);
      expect(find.byType(PlayerControls), findsNothing);
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);
      expect(find.byKey(const Key('next_voice_btn')), findsNothing);
      expect(find.byKey(const Key('model_chip_label')), findsOneWidget);
      expect(find.text('SM8750 · v79'), findsOneWidget);

      // v4 functionalist list: name + size + capabilities, muted coming_soon row.
      expect(find.text('VoxCPM2 2.0B'), findsOneWidget);
      expect(find.text('1.57 GB'), findsOneWidget);
      expect(find.text('文字转语音 · 音色克隆'), findsOneWidget);
      expect(find.text('音乐生成'), findsOneWidget);
      expect(find.text('即将支持'), findsOneWidget);

      // Strictly NO "推荐" badge or sample rate noise.
      expect(find.textContaining('推荐'), findsNothing);
      expect(find.textContaining('kHz'), findsNothing);

      // Coming-soon row is non-selectable.
      await tester.tap(find.byKey(const Key('model_row_music_gen')));
      await tester.pumpAndSettle();
      expect(find.text('VoxCPM2 2.0B'), findsOneWidget);
    },
  );

  testWidgets(
    '3-way mutually exclusive source selector updates hint and bottom CTA',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..remoteCatalogJson = File('assets/models.json').readAsStringSync();

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      // Default zh locale picks CN Mirror.
      expect(find.text('魔搭中国版 modelscope.cn'), findsOneWidget);
      expect(find.text('从国内站下载'), findsOneWidget);

      // Switch to International.
      await tester.tap(find.byKey(const Key('model_source_intl')));
      await tester.pumpAndSettle();
      expect(find.text('Hugging Face · huggingface.co'), findsOneWidget);
      expect(find.text('从国际站下载'), findsOneWidget);

      // Unpublished .bbpack target shows honest notice and disables CTA (no dead browser link).
      expect(find.byKey(const Key('model_source_unpublished_notice')), findsOneWidget);
      final ctaButton = tester.widget<FilledButton>(find.byKey(const Key('model_primary_cta')));
      expect(ctaButton.onPressed, isNull);
      expect(bridge.openedExternalUrls, isEmpty);

      // Switch to Local Folder.
      await tester.tap(find.byKey(const Key('model_source_local')));
      await tester.pumpAndSettle();
      expect(find.text('选择手机中已有的 .bbpack 或 .qtts 文件夹，无需联网'), findsOneWidget);
      expect(find.text('选择文件夹并导入'), findsOneWidget);
    },
  );

  testWidgets(
    'Local folder import handles cancel, empty error, and success transition to ready reader',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_source_local')));
      await tester.pumpAndSettle();

      // 1. Cancel returns quietly without error snack.
      bridge.importModelFolderResult = const ModelImportResult(
        ok: false,
        code: 'CANCELLED',
      );
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();
      expect(bridge.importModelFolderCalls, 1);
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);

      // 2. Empty folder shows concise snackbar.
      bridge.importModelFolderResult = const ModelImportResult(
        ok: false,
        code: 'NO_QTTS_FOUND',
      );
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();
      expect(find.text('文件夹中未找到可用的 .bbpack 或 .qtts 模型'), findsOneWidget);

      // 3. Success imports & transitions cleanly into ready reader.
      bridge.importModelFolderResult = const ModelImportResult(
        ok: true,
        importedFiles: ['voxcpm2.qtts'],
        initialized: true,
      );
      bridge.engineStatus = const EngineStatus(
        ready: true,
        modelName: 'voxcpm2.qtts',
        htpActive: true,
      );
      bridge.voices = FakeVoicePlatformBridge.sampleSpeakers();
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byType(VoiceHeader), findsOneWidget);
      expect(find.byType(PlayerControls), findsOneWidget);
    },
  );

  testWidgets(
    'Recheck link transitions cleanly from onboarding to ready reader when pack is detected',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
      tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();
      expect(find.text('Select Model'), findsOneWidget);
      expect(find.textContaining('Recommended'), findsNothing);
      expect(find.textContaining('kHz'), findsNothing);

      bridge.engineStatus = const EngineStatus(
        ready: true,
        modelName: 'voxcpm2.qtts',
        htpActive: true,
      );
      bridge.voices = FakeVoicePlatformBridge.sampleSpeakers();
      await tester.tap(find.byKey(const Key('model_recheck_link')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byType(VoiceHeader), findsOneWidget);
    },
  );

  testWidgets(
    'In-app .qtts download calls bridge downloader and handles remote catalog refresh',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )
        ..remoteCatalogJson = '''
{
  "schemaVersion": 1,
  "updatedAt": "2026-12-21",
  "models": [
    {
      "id": "voxcpm2",
      "name": "VoxCPM2 2.0B",
      "sizeBytes": 1681376732,
      "capabilities": ["tts", "voice_clone"],
      "status": "available",
      "targets": {
        "v79": {
          "version": "model-v2",
          "fileName": "voxcpm2-v79.qtts",
          "sizeBytes": 1681376732,
          "sha256": "$validSha",
          "cnPath": "releases/v2/voxcpm2-v79.qtts",
          "intlUrl": "https://github.com/keanji-x/bellbird/releases/download/v2/voxcpm2-v79.qtts"
        }
      }
    }
  ]
}
'''
        ..downloadModelResult = const ModelTransferResult(
          ok: true,
          code: 'OK',
          fileName: 'voxcpm2-v79.qtts',
          initialized: true,
        );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      expect(bridge.fetchedCatalogSources, contains('cn'));
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();

      expect(bridge.downloadModelCalls, 1);
      expect(
        bridge.lastDownloadUrl,
        'https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/v2/voxcpm2-v79.qtts',
      );
      expect(bridge.lastDownloadFileName, 'voxcpm2-v79.qtts');
      expect(bridge.lastDownloadSha256, validSha);
    },
  );

  testWidgets(
    'Manage mode opens from ReadingSettingsSheet and displays installed local models',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
      )..installedLocalModels = const [
          InstalledLocalModel(fileName: 'voxcpm2.qtts', sizeBytes: 1681376732),
        ];

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byKey(const Key('settings_models_row')));
      await tester.tap(find.byKey(const Key('settings_models_row')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(find.byKey(const Key('model_selection_back_btn')), findsOneWidget);
      expect(find.text('已安装'), findsOneWidget);
      expect(find.text('voxcpm2.qtts'), findsOneWidget);
      expect(find.text('当前使用'), findsOneWidget);
      expect(find.byKey(const Key('model_manage_import_btn')), findsOneWidget);

      // Tapping an uninstalled/catalog row reveals the 3-way source selector.
      await tester.tap(find.byKey(const Key('model_row_voxcpm2')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_source_cn')), findsOneWidget);
      expect(find.byKey(const Key('model_source_intl')), findsOneWidget);
      expect(find.byKey(const Key('model_source_local')), findsOneWidget);
      expect(find.byKey(const Key('model_primary_cta')), findsOneWidget);

      await tester.tap(find.byKey(const Key('model_selection_back_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
    },
  );

  testWidgets(
    'Source switch ignores stale out-of-order fetchModelCatalog response',
    (tester) async {
      final cnCompleter = Completer<String?>();
      final intlCompleter = Completer<String?>();
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..onFetchModelCatalog = (source) =>
            source == 'cn' ? cnCompleter.future : intlCompleter.future;

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      await tester.tap(find.byKey(const Key('model_source_intl')));
      await tester.pump();

      // Newer INTL response completes first.
      intlCompleter.complete('''
{"schemaVersion":1,"updatedAt":"2026-12-22","models":[{"id":"intl_fresh","name":"INTL Fresh Model","sizeBytes":1073741824,"capabilities":["tts"],"status":"available","targets":{}}]}
''');
      await tester.pumpAndSettle();
      expect(find.text('INTL Fresh Model'), findsOneWidget);

      // Stale CN response completes later and MUST be ignored.
      cnCompleter.complete('''
{"schemaVersion":1,"updatedAt":"2026-12-20","models":[{"id":"cn_stale","name":"CN Stale Model","sizeBytes":1073741824,"capabilities":["tts"],"status":"available","targets":{}}]}
''');
      await tester.pumpAndSettle();
      expect(find.text('INTL Fresh Model'), findsOneWidget);
      expect(find.text('CN Stale Model'), findsNothing);
    },
  );

  testWidgets(
    'Download busy state stays active until downloadModel future settles',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final downloadCompleter = Completer<ModelTransferResult>();
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v2","fileName":"voxcpm2.qtts","sizeBytes":1681376732,"sha256":"$validSha","cnPath":"v2/voxcpm2.qtts","intlUrl":""}}}]}
'''
        ..onDownloadModel = () => downloadCompleter.future;

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);

      // Premature terminal EventChannel event must NOT clear busy state.
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'cancelled',
          fileName: 'voxcpm2.qtts',
          downloadedBytes: 100,
          totalBytes: 1000,
          progress: 0.1,
        ),
      );
      await tester.pump();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
      expect(find.byKey(const Key('model_primary_cta')), findsNothing);

      // Tapping cancel keeps busy state until downloadModel() settles.
      await tester.tap(find.byKey(const Key('model_cancel_download_btn')));
      await tester.pump();
      expect(bridge.cancelModelDownloadCalls, 1);
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
      expect(find.byKey(const Key('model_primary_cta')), findsNothing);

      // Settling future finally clears busy state.
      downloadCompleter.complete(
        const ModelTransferResult(
          ok: false,
          code: 'CANCELLED',
          fileName: 'voxcpm2.qtts',
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(find.byKey(const Key('model_primary_cta')), findsOneWidget);
    },
  );

  testWidgets(
    'Manage mode tapping installed model calls selectLocalModel and shows restart notice',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(fileName: 'model_a.qtts', sizeBytes: 1681376732),
          InstalledLocalModel(fileName: 'model_b.qtts', sizeBytes: 1200000000),
        ]
        ..selectLocalModelResult = const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'model_b.qtts',
          initialized: true,
          requiresRestart: true,
        );

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
              ),
              engineStatus: const EngineStatus(
                ready: true,
                modelName: 'model_a.qtts',
                modelSourceKey: 'private_files',
                htpActive: true,
              ),
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('installed_model_row_model_b.qtts')));
      await tester.pumpAndSettle();

      expect(bridge.selectedLocalModels, ['model_b.qtts']);
      expect(find.text('已设为默认模型，重启应用后生效'), findsOneWidget);
    },
  );

  testWidgets(
    'Saved model with initialized=false shows distinct feedback and does not call onModelReady',
    (tester) async {
      var readyCalls = 0;
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..importModelFolderResult = const ModelImportResult(
          ok: true,
          importedFiles: ['saved.qtts'],
          initialized: false,
        );

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
                onModelReady: () async {
                  readyCalls++;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_source_local')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();

      expect(readyCalls, 0);
      expect(find.text('模型文件已保存，请重启或检查芯片匹配'), findsOneWidget);
    },
  );

  testWidgets(
    'switching source resets to bundled fallback when new source fetch fails',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: false),
      )..onFetchModelCatalog = (source) async {
          if (source == 'cn') {
            return '{"schemaVersion":1,"updatedAt":"2026-12-20","models":[{"id":"cn_only","name":"CN Only Model","sizeBytes":1024,"capabilities":["tts"],"status":"available","targets":{}}]}';
          }
          return null;
        };

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('CN Only Model'), findsOneWidget);

      await tester.tap(find.byKey(const Key('model_source_intl')));
      await tester.pumpAndSettle();
      // Failed intl fetch must NOT retain CN-only catalog.
      expect(find.text('CN Only Model'), findsNothing);
      expect(find.text('VoxCPM2 2.0B'), findsOneWidget);
    },
  );

  testWidgets(
    'Manage mode distinguishes companion/APK active model from same-named local file',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'companion:io.bellbird.pack.v79:1:100',
          htpActive: true,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(fileName: 'voxcpm2.qtts', sizeBytes: 1681376732),
        ]
        ..selectLocalModelResult = const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'voxcpm2.qtts',
          initialized: false,
          requiresRestart: true,
        );

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
              ),
              engineStatus: const EngineStatus(
                ready: true,
                modelName: 'voxcpm2.qtts',
                modelSourceKey: 'companion:io.bellbird.pack.v79:1:100',
                htpActive: true,
              ),
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Both the active companion row and the local file row appear; only ONE is "当前使用".
      expect(find.byKey(const Key('installed_active_pack_row')), findsOneWidget);
      expect(find.byKey(const Key('installed_model_row_voxcpm2.qtts')), findsOneWidget);
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_active_pack_row')),
          matching: find.text('当前使用'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_voxcpm2.qtts')),
          matching: find.text('已安装'),
        ),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const Key('installed_model_row_voxcpm2.qtts')));
      await tester.pumpAndSettle();
      expect(bridge.selectedLocalModels, ['voxcpm2.qtts']);
      expect(find.text('当前使用'), findsOneWidget);
      expect(find.text('重启生效'), findsOneWidget);
    },
  );

  testWidgets(
    'minAppVersionCode > appVersionCode blocks download and shows update notice',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"model-v5","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":500,"cnPath":"v5/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}}]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_update_required_notice')), findsOneWidget);
      expect(find.text('需更新 Bellbird 主程序后使用'), findsOneWidget);
      final btn = tester.widget<FilledButton>(find.byKey(const Key('model_primary_cta')));
      expect(btn.onPressed, isNull);
      expect(bridge.downloadModelCalls, 0);
    },
  );

  testWidgets(
    '.bbpack download maps friendly error codes for storage, signature, version, and arch',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"model-v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":10,"cnPath":"v4/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}}]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      const cases = [
        ('INSUFFICIENT_STORAGE', '存储空间不足，请清理空间后重试'),
        ('UNTRUSTED_SIGNATURE', '模型包签名校验未通过'),
        ('APP_UPDATE_REQUIRED', '需更新 Bellbird 主程序后使用'),
        ('ARCH_INCOMPATIBLE', '该模型与本机芯片架构不匹配'),
      ];
      for (final (code, expectedMsg) in cases) {
        bridge.downloadModelResult = ModelTransferResult(ok: false, code: code);
        await tester.tap(find.byKey(const Key('model_primary_cta')));
        await tester.pumpAndSettle();
        expect(find.text(expectedMsg), findsOneWidget);
        ScaffoldMessenger.of(tester.element(find.byKey(const Key('model_primary_cta'))))
            .clearSnackBars();
        await tester.pumpAndSettle();
      }
      expect(bridge.lastDownloadFileName, 'bellbird-voxcpm2-v79.bbpack');
      expect(bridge.lastDownloadExpectedBytes, 1681376732);
    },
  );

  testWidgets(
    'Manage mode lists multiple .bbpack archives, detects active bbpack, switches, and deletes with confirmation',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:vox_v79_a:sig_aaa',
          htpActive: true,
        ),
      )..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'vox_v79_a',
            sizeBytes: 1681376732,
            sourceKey: 'bbpack:vox_v79_a:sig_aaa',
            packId: 'vox_v79_a',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            version: 'model-v4',
            targetArch: 'v79',
            hasAccel: true,
            minAppVersionCode: 10,
            compatible: true,
            format: 'bbpack',
          ),
          InstalledLocalModel(
            fileName: 'vox_v79_b',
            sizeBytes: 1500000000,
            sourceKey: 'bbpack:vox_v79_b:sig_bbb',
            packId: 'vox_v79_b',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            version: 'model-v5',
            targetArch: 'v79',
            hasAccel: true,
            minAppVersionCode: 10,
            compatible: true,
            format: 'bbpack',
          ),
          InstalledLocalModel(
            fileName: 'vox_future',
            sizeBytes: 1700000000,
            sourceKey: 'bbpack:vox_future:sig_ccc',
            packId: 'vox_future',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            version: 'model-v9',
            targetArch: 'v79',
            hasAccel: true,
            minAppVersionCode: 999,
            compatible: false,
            incompatibleReason: 'APP_UPDATE_REQUIRED',
            format: 'bbpack',
          ),
        ];

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Active bbpack matches via bbpack:<packId>: prefix; no duplicate external row.
      expect(find.byKey(const Key('installed_active_pack_row')), findsNothing);
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_vox_v79_a')),
          matching: find.text('当前使用'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_vox_future')),
          matching: find.text('需更新主程序'),
        ),
        findsOneWidget,
      );

      // Incompatible pack cannot be selected.
      await tester.tap(
        find.byKey(const Key('installed_model_row_vox_future')),
        warnIfMissed: false,
      );
      await tester.pumpAndSettle();
      expect(bridge.selectedLocalModels, isEmpty);

      // Compatible inactive pack can be switched.
      await tester.tap(find.byKey(const Key('installed_model_row_vox_v79_b')));
      await tester.pumpAndSettle();
      expect(bridge.selectedLocalModels, ['vox_v79_b']);

      // Deleting a pack requires confirmation dialog and refreshes installed list.
      await tester.tap(find.byKey(const Key('delete_model_btn_vox_future')));
      await tester.pumpAndSettle();
      expect(find.text('删除模型？'), findsOneWidget);
      await tester.tap(find.byKey(const Key('confirm_delete_model_btn')));
      await tester.pumpAndSettle();

      expect(bridge.deletedLocalModels, ['vox_future']);
      expect(find.byKey(const Key('installed_model_row_vox_future')), findsNothing);
      expect(find.text('已删除模型'), findsOneWidget);
    },
  );

  testWidgets(
    'appVersionCode == 0 blocks download fail-closed and recheck recovers',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
        deviceModelGuideInfo: const DeviceModelGuideInfo(
          displaySocCode: 'SM8750',
          hexagonArch: 'v79',
          supportTier: 'verified',
          appVersionCode: 400,
        ),
      )..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"model-v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v4/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}}]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  appVersionCode: 0,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_version_unknown_notice')), findsOneWidget);
      final blockedBtn = tester.widget<FilledButton>(find.byKey(const Key('model_primary_cta')));
      expect(blockedBtn.onPressed, isNull);
      expect(bridge.downloadModelCalls, 0);

      // Recheck refreshes guide -> appVersionCode: 400 -> unblocks download.
      await tester.tap(find.byKey(const Key('model_version_recheck_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_version_unknown_notice')), findsNothing);
      final unblockedBtn = tester.widget<FilledButton>(find.byKey(const Key('model_primary_cta')));
      expect(unblockedBtn.onPressed, isNotNull);
    },
  );

  testWidgets(
    'Upgraded .bbpack with same packId but different sourceKey does not inherit old active state or benchmark',
    (tester) async {
      const oldBench = ModelBenchmarkRecord(
        modelKey: 'bbpack:vox_v79:hash_v1:model.qtts',
        modelName: 'model.qtts',
        modelSourceKey: 'bbpack:vox_v79:hash_v1',
        rtf: 0.550,
        firstPcmMs: 280,
        htpActive: true,
        chipCode: 'SM8750',
        hexagonArch: 'v79',
        testedAtMs: 1700000000010,
      );
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:vox_v79:hash_v1',
          htpActive: true,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'vox_v79',
            sizeBytes: 1681376732,
            sourceKey: 'bbpack:vox_v79:hash_v2',
            packId: 'vox_v79',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            version: 'model-v5',
            targetArch: 'v79',
            hasAccel: true,
            minAppVersionCode: 10,
            compatible: true,
            format: 'bbpack',
          ),
        ]
        ..modelBenchmarks = {oldBench.modelKey: oldBench};

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Old v1 active engine appears separately; new v2 row must NOT be marked active or show v1 RTF.
      expect(find.byKey(const Key('installed_active_pack_row')), findsOneWidget);
      final v2Row = find.byKey(const Key('installed_model_row_vox_v79'));
      expect(
        find.descendant(of: v2Row, matching: find.text('当前使用')),
        findsNothing,
      );
      expect(
        find.descendant(of: v2Row, matching: find.textContaining('0.550')),
        findsNothing,
      );
      expect(
        find.descendant(of: v2Row, matching: find.textContaining('未跑分')),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'Deleting local model clears benchmark cache so re-imported same-name file shows 未跑分',
    (tester) async {
      const bench = ModelBenchmarkRecord(
        modelKey: 'private_files:custom.qtts',
        modelName: 'custom.qtts',
        modelSourceKey: 'private_files',
        rtf: 0.610,
        firstPcmMs: 300,
        htpActive: false,
        chipCode: 'SM8750',
        hexagonArch: 'v79',
        testedAtMs: 1700000000010,
      );
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'other.qtts',
          modelSourceKey: 'private_files',
          htpActive: false,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(fileName: 'other.qtts', sizeBytes: 1000000000),
          InstalledLocalModel(fileName: 'custom.qtts', sizeBytes: 1200000000),
        ]
        ..modelBenchmarks = {bench.modelKey: bench};

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_custom.qtts')),
          matching: find.textContaining('0.610'),
        ),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const Key('delete_model_btn_custom.qtts')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('confirm_delete_model_btn')));
      await tester.pumpAndSettle();

      expect(bridge.modelBenchmarks.containsKey('private_files:custom.qtts'), isFalse);

      // Re-import same-named file and open manage page fresh -> must show 未跑分.
      bridge.installedLocalModels = const [
        InstalledLocalModel(fileName: 'other.qtts', sizeBytes: 1000000000),
        InstalledLocalModel(fileName: 'custom.qtts', sizeBytes: 1200000000),
      ];
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              key: const ValueKey('reopened_manage'),
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_custom.qtts')),
          matching: find.textContaining('未跑分'),
        ),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'Onboarding shows cardless unsupported guidance for v69, MT6991, and Kirin with zero download CTA and clipboard fallback',
    (tester) async {
      String? copiedClipboard;
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        (call) async {
          if (call.method == 'Clipboard.setData') {
            copiedClipboard = (call.arguments as Map)['text'] as String?;
          }
          return null;
        },
      );
      addTearDown(
        () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          null,
        ),
      );

      final cases = [
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'SM8475',
            hardware: 'qcom',
            board: 'taro',
            displaySocCode: 'SM8475',
            chipNameZh: '骁龙 8+ Gen 1',
            chipNameEn: 'Snapdragon 8+ Gen 1',
            vendor: 'qualcomm',
            targetTag: 'qnn:v69',
            hexagonArch: 'v69',
            supportTier: 'verified',
            chipSupportState: ChipSupportState.unsupported,
            unsupportedReason: 'v69_no_w4a16',
          ),
          expectedSnippet: '缺少原生 W4A16 NPU 指令',
        ),
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'MT6991',
            hardware: 'mt6991',
            board: 'mt6991',
            displaySocCode: 'MT6991',
            chipNameZh: '天玑 9400+',
            chipNameEn: 'Dimensity 9400+',
            vendor: 'mediatek',
            targetTag: 'vulkan:compute',
            hexagonArch: '',
            supportTier: 'detect_only',
            chipSupportState: ChipSupportState.unsupported,
            unsupportedReason: 'mediatek_npu_closed',
          ),
          expectedSnippet: 'Vulkan GPU',
        ),
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'Kirin 9010',
            hardware: 'kirin9010',
            board: 'kirin9010',
            displaySocCode: 'Kirin 9010',
            vendor: 'hisilicon',
            targetTag: 'unknown',
            hexagonArch: '',
            supportTier: 'unsupported',
            chipSupportState: ChipSupportState.unsupported,
            unsupportedReason: 'non_qualcomm_npu',
          ),
          expectedSnippet: '仅支持具备原生 W4A16 加速的高通骁龙 NPU',
        ),
      ];

      for (final c in cases) {
        copiedClipboard = null;
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
          deviceModelGuideInfo: c.guide,
        )..openExternalUrlResult = false;

        await tester.pumpWidget(
          MaterialApp(
            key: ValueKey('unsupported_${c.guide.displaySocCode}'),
            home: AppLanguageScope(
              controller: AppLanguageController(AppLanguage.zh),
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: c.guide,
                  engineStatus: const EngineStatus(ready: false),
                  onboarding: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('chip_guidance_unsupported')), findsOneWidget);
        expect(find.byKey(const Key('model_primary_cta')), findsNothing);
        expect(find.byKey(const Key('model_source_cn')), findsNothing);
        expect(find.text('暂不支持此芯片'), findsOneWidget);
        expect(find.textContaining(c.expectedSnippet), findsOneWidget);
        expect(find.textContaining('8 Elite Gen 6 (v85)'), findsOneWidget);
        expect(find.textContaining('8 Elite Gen 5 (v81)'), findsOneWidget);

        // Browser open failure falls back to copying link + snackbar.
        await tester.tap(find.byKey(const Key('chip_primary_btn')));
        await tester.pumpAndSettle();
        expect(
          bridge.openedExternalUrls.last,
          'https://keanji-x.github.io/bellbird/download.html?lang=zh',
        );
        expect(
          copiedClipboard,
          'https://keanji-x.github.io/bellbird/download.html?lang=zh',
        );
        expect(find.text('未能打开系统浏览器，已复制链接'), findsOneWidget);
        ScaffoldMessenger.of(
          tester.element(find.byKey(const Key('chip_primary_btn'))),
        ).clearSnackBars();
        await tester.pumpAndSettle();

        // Secondary CTA opens device report issue template.
        await tester.tap(find.byKey(const Key('chip_secondary_btn')));
        await tester.pumpAndSettle();
        expect(
          bridge.openedExternalUrls.last,
          DeviceModelGuideInfo.deviceReportIssueUrl,
        );
      }
    },
  );

  testWidgets(
    'Onboarding shows needs_adaptation guidance for detect_only SM8635 and unknown SM9999 with zero PII copy',
    (tester) async {
      String? copiedClipboard;
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        (call) async {
          if (call.method == 'Clipboard.setData') {
            copiedClipboard = (call.arguments as Map)['text'] as String?;
          }
          return null;
        },
      );
      addTearDown(
        () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          null,
        ),
      );

      final cases = [
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'SM8635',
            hardware: 'qcom',
            board: 'pineapple',
            displaySocCode: 'SM8635',
            chipNameZh: '骁龙 8s Gen 3',
            chipNameEn: 'Snapdragon 8s Gen 3',
            vendor: 'qualcomm',
            targetTag: 'qnn:v73',
            hexagonArch: 'v73',
            supportTier: 'detect_only',
            chipSupportState: ChipSupportState.needsAdaptation,
          ),
          expectedTitle: '芯片待适配验证',
        ),
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'SM9999',
            hardware: 'qcom',
            board: 'canoe',
            displaySocCode: 'SM9999',
            vendor: '',
            targetTag: 'unknown',
            hexagonArch: '',
            supportTier: 'unknown',
            chipSupportState: ChipSupportState.needsAdaptation,
          ),
          expectedTitle: '暂未识别本机芯片',
        ),
      ];

      for (final c in cases) {
        copiedClipboard = null;
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
          deviceModelGuideInfo: c.guide,
        );

        await tester.pumpWidget(
          MaterialApp(
            key: ValueKey('needs_adaptation_${c.guide.displaySocCode}'),
            home: AppLanguageScope(
              controller: AppLanguageController(AppLanguage.zh),
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: c.guide,
                  engineStatus: const EngineStatus(ready: false),
                  onboarding: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('chip_guidance_needs_adaptation')),
          findsOneWidget,
        );
        expect(find.byKey(const Key('model_primary_cta')), findsNothing);
        expect(find.text(c.expectedTitle), findsOneWidget);
        expect(find.byKey(const Key('chip_sanitized_summary')), findsOneWidget);

        await tester.tap(find.byKey(const Key('chip_copy_hardware_btn')));
        await tester.pumpAndSettle();
        expect(find.text('已复制脱敏硬件信息'), findsOneWidget);
        expect(copiedClipboard, isNotNull);
        expect(copiedClipboard, contains('soc_model: ${c.guide.socModel}'));
        expect(copiedClipboard, contains('hardware: ${c.guide.hardware}'));
        expect(copiedClipboard, contains('board: ${c.guide.board}'));
        expect(copiedClipboard, contains('target_tag: ${c.guide.targetTag}'));
        expect(copiedClipboard, contains('support_tier: ${c.guide.supportTier}'));
        expect(copiedClipboard!.toLowerCase(), isNot(contains('imei')));
        expect(copiedClipboard!.toLowerCase(), isNot(contains('serialno')));
        expect(copiedClipboard!.toLowerCase(), isNot(contains('android_id')));
        ScaffoldMessenger.of(
          tester.element(find.byKey(const Key('chip_copy_hardware_btn'))),
        ).clearSnackBars();
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('chip_submit_report_btn')));
        await tester.pumpAndSettle();
        expect(
          bridge.openedExternalUrls.last,
          DeviceModelGuideInfo.deviceReportIssueUrl,
        );

        await tester.tap(find.byKey(const Key('chip_download_detect_btn')));
        await tester.pumpAndSettle();
        expect(
          bridge.openedExternalUrls.last,
          DeviceModelGuideInfo.detectApkReleaseUrl,
        );
      }
    },
  );

  testWidgets(
    'Supported SM8850 (v81) and SM8750 (v79) keep normal onboarding flow and didUpdateWidget transitions from fallback',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      );

      // Start from fallback (needs_adaptation with empty displaySocCode).
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: DeviceModelGuideInfo.fallback(),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('chip_guidance_needs_adaptation')), findsOneWidget);

      // Asynchronously update widget.guide to supported SM8850 (v81).
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  socModel: 'SM8850',
                  hardware: 'qcom',
                  displaySocCode: 'SM8850',
                  chipNameZh: '骁龙 8 至尊版 Gen 5',
                  chipNameEn: 'Snapdragon 8 Elite Gen 5',
                  vendor: 'qualcomm',
                  targetTag: 'qnn:v81',
                  hexagonArch: 'v81',
                  supportTier: 'compat',
                  chipSupportState: ChipSupportState.supported,
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('chip_guidance_needs_adaptation')), findsNothing);
      expect(find.text('SM8850 · v81'), findsOneWidget);
      expect(find.byKey(const Key('model_source_cn')), findsOneWidget);

      // Update to supported SM8750 (v79).
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  socModel: 'SM8750',
                  hardware: 'qcom',
                  displaySocCode: 'SM8750',
                  chipNameZh: '骁龙 8 至尊版',
                  chipNameEn: 'Snapdragon 8 Elite',
                  vendor: 'qualcomm',
                  targetTag: 'qnn:v79',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  chipSupportState: ChipSupportState.supported,
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('SM8750 · v79'), findsOneWidget);
      expect(find.byKey(const Key('model_source_cn')), findsOneWidget);
    },
  );

  testWidgets(
    'Manage mode preserves installed models on unsupported chip and disables online download CTA',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'dev_sideload.qtts',
          modelSourceKey: 'private_files',
          htpActive: false,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(fileName: 'dev_sideload.qtts', sizeBytes: 1200000000),
        ]
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v69":{"version":"v1","fileName":"bellbird-voxcpm2-v69.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v1/bellbird-voxcpm2-v69.bbpack","intlUrl":""}}}]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                socModel: 'SM8475',
                hardware: 'qcom',
                board: 'taro',
                displaySocCode: 'SM8475',
                chipNameZh: '骁龙 8+ Gen 1',
                vendor: 'qualcomm',
                targetTag: 'qnn:v69',
                hexagonArch: 'v69',
                supportTier: 'verified',
                chipSupportState: ChipSupportState.unsupported,
                unsupportedReason: 'v69_no_w4a16',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Installed model list remains visible and accessible.
      expect(find.text('已安装'), findsOneWidget);
      expect(find.text('dev_sideload.qtts'), findsOneWidget);
      expect(find.byKey(const Key('chip_manage_notice')), findsOneWidget);
      expect(find.text('查看支持机型 ›'), findsOneWidget);

      // Opening acquire UI keeps online download disabled for unsupported chip.
      await tester.tap(find.byKey(const Key('model_row_voxcpm2')));
      await tester.pumpAndSettle();
      final onlineBtn = tester.widget<FilledButton>(find.byKey(const Key('model_primary_cta')));
      expect(onlineBtn.onPressed, isNull);

      // Local folder import remains enabled for developer sideloading.
      await tester.ensureVisible(find.byKey(const Key('model_source_local')));
      await tester.tap(find.byKey(const Key('model_source_local')));
      await tester.pumpAndSettle();
      final localBtn = tester.widget<FilledButton>(find.byKey(const Key('model_primary_cta')));
      expect(localBtn.onPressed, isNotNull);
    },
  );

  test('V85 needs an authorized chipset before recommending an NPU pack', () {
    const verified = DeviceModelGuideInfo(
      socModel: 'SM8950',
      vendor: 'qualcomm',
      targetTag: 'qnn:v85',
      supportTier: 'verified',
    );
    const unverified = DeviceModelGuideInfo(
      vendor: 'qualcomm',
      hexagonArch: 'v85',
      supportTier: 'detect_only',
    );
    expect(verified.chipSupportState, ChipSupportState.supported);
    expect(unverified.chipSupportState, ChipSupportState.needsAdaptation);
  });

  test(
    'sanitizedHardwareSummary redacts identifier-like, MAC, and malformed ROM strings',
    () {
      const dirty = DeviceModelGuideInfo(
        socModel: 'SN123456789012345',
        hardware: 'aa:bb:cc:dd:ee:ff',
        board: 'board_000000000000000',
        targetTag: 'unknown',
        supportTier: 'unknown',
      );
      final summary = dirty.sanitizedHardwareSummary();
      expect(summary, contains('soc_model: redacted'));
      expect(summary, contains('hardware: redacted'));
      expect(summary, contains('board: redacted'));
      expect(summary, isNot(contains('123456789012345')));
      expect(summary, isNot(contains('aa:bb:cc:dd:ee:ff')));
      expect(summary, isNot(contains('000000000000000')));
    },
  );

  testWidgets(
    'Transitioning guide to unsupported cancels in-flight download and suppresses onModelReady',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final downloadCompleter = Completer<ModelTransferResult>();
      var readyCalls = 0;
      var cancelCalls = 0;
      final bridge = _CancelCountingBridge(
        onCancel: () => cancelCalls++,
        onDownload: () => downloadCompleter.future,
      )
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v4/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}}]}
''';

      Widget buildApp(DeviceModelGuideInfo guide) => MaterialApp(
            home: AppLanguageScope(
              controller: AppLanguageController(AppLanguage.zh),
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: guide,
                  engineStatus: const EngineStatus(ready: false),
                  onboarding: true,
                  onModelReady: () async => readyCalls++,
                ),
              ),
            ),
          );

      await tester.pumpWidget(
        buildApp(
          const DeviceModelGuideInfo(
            socModel: 'SM8750',
            hardware: 'qcom',
            displaySocCode: 'SM8750',
            vendor: 'qualcomm',
            targetTag: 'qnn:v79',
            hexagonArch: 'v79',
            supportTier: 'verified',
            chipSupportState: ChipSupportState.supported,
            appVersionCode: 400,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);

      // Parent flips guide to unsupported mid-download.
      await tester.pumpWidget(
        buildApp(
          const DeviceModelGuideInfo(
            socModel: 'MT6991',
            hardware: 'mt6991',
            displaySocCode: 'MT6991',
            vendor: 'mediatek',
            targetTag: 'vulkan:compute',
            supportTier: 'detect_only',
            chipSupportState: ChipSupportState.unsupported,
            unsupportedReason: 'mediatek_npu_closed',
            appVersionCode: 400,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(cancelCalls, 1);
      expect(find.byKey(const Key('chip_guidance_unsupported')), findsOneWidget);

      // Even if the native future resolves ok late, onModelReady MUST NOT fire.
      downloadCompleter.complete(
        const ModelTransferResult(ok: true, code: 'OK', initialized: true),
      );
      await tester.pumpAndSettle();
      expect(readyCalls, 0);
    },
  );
}

class _CancelCountingBridge extends FakeVoicePlatformBridge {
  _CancelCountingBridge({
    required this.onCancel,
    required Future<ModelTransferResult> Function() onDownload,
  }) : super(voices: const [], engineStatus: const EngineStatus(ready: false)) {
    onDownloadModel = onDownload;
  }

  final VoidCallback onCancel;

  @override
  Future<bool> cancelModelDownload() async {
    onCancel();
    return true;
  }
}
