import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import '../models/diagnostic_snapshot.dart';
import '../models/voice_models.dart';

/// User-selectable UI language preference persisted in platform preferences.
enum AppLanguage {
  system('system'),
  en('en'),
  es('es'),
  zh('zh');

  const AppLanguage(this.storageKey);

  final String storageKey;

  static AppLanguage fromStorageKey(String? raw) =>
      switch (raw?.trim().toLowerCase()) {
        'en' => AppLanguage.en,
        'es' => AppLanguage.es,
        'zh' => AppLanguage.zh,
        _ => AppLanguage.system,
      };
}

/// Reactive controller holding the user's selected UI language preference.
class AppLanguageController extends ChangeNotifier {
  AppLanguageController([AppLanguage initial = AppLanguage.system])
    : _preference = initial;

  AppLanguage _preference;

  AppLanguage get preference => _preference;

  Locale? get localeOverride => switch (_preference) {
    AppLanguage.en => const Locale('en'),
    AppLanguage.es => const Locale('es'),
    AppLanguage.zh => const Locale('zh'),
    AppLanguage.system => null,
  };

  void setPreference(AppLanguage next) {
    if (_preference == next) return;
    _preference = next;
    notifyListeners();
  }
}

/// Propagates [AppLanguageController] to pages, sheets, and pushed routes.
class AppLanguageScope extends InheritedNotifier<AppLanguageController> {
  const AppLanguageScope({
    super.key,
    required AppLanguageController controller,
    required super.child,
  }) : super(notifier: controller);

  static AppLanguageController? maybeOf(BuildContext context) => context
      .dependOnInheritedWidgetOfExactType<AppLanguageScope>()
      ?.notifier;

  static AppLanguageController of(BuildContext context) {
    final controller = maybeOf(context);
    assert(controller != null, 'No AppLanguageScope found in context');
    return controller!;
  }
}

class _AppStringsDelegate extends LocalizationsDelegate<AppStrings> {
  const _AppStringsDelegate();

  @override
  bool isSupported(Locale locale) {
    final code = locale.languageCode.toLowerCase();
    return code == 'en' || code == 'es' || code == 'zh';
  }

  @override
  Future<AppStrings> load(Locale locale) =>
      SynchronousFuture<AppStrings>(AppStrings.forLocale(locale));

  @override
  bool shouldReload(_AppStringsDelegate old) => false;
}

/// Lightweight English / Spanish / Simplified Chinese localization catalog for Bellbird.
///
/// Primary `zh*` system locales resolve to Simplified Chinese, primary `es*`
/// locales (e.g. `es_ES`, `es_MX`, `es_419`) resolve to Spanish, and all other
/// locales resolve to English by default.
class AppStrings {
  const AppStrings._({required this.languageCode});

  static const AppStrings en = AppStrings._(languageCode: 'en');
  static const AppStrings es = AppStrings._(languageCode: 'es');
  static const AppStrings zh = AppStrings._(languageCode: 'zh');

  static const List<Locale> supportedLocales = [
    Locale('en'),
    Locale('es'),
    Locale('zh'),
  ];

  static const LocalizationsDelegate<AppStrings> delegate =
      _AppStringsDelegate();

  static List<LocalizationsDelegate<dynamic>> get localizationsDelegates => [
    delegate,
    ...GlobalMaterialLocalizations.delegates,
  ];

  final String languageCode;

  bool get isZh => languageCode == 'zh';
  bool get isEs => languageCode == 'es';

  String _pick({required String en, required String es, required String zh}) =>
      switch (languageCode) {
        'zh' => zh,
        'es' => es,
        _ => en,
      };

  static bool isChineseLocale(Locale? locale) =>
      locale != null && locale.languageCode.toLowerCase() == 'zh';

  static bool isSpanishLocale(Locale? locale) =>
      locale != null && locale.languageCode.toLowerCase() == 'es';

  static AppStrings forLocale(Locale? locale) {
    if (isChineseLocale(locale)) return zh;
    if (isSpanishLocale(locale)) return es;
    return en;
  }

  /// Resolve system locale list: primary `zh*` -> Simplified Chinese;
  /// primary `es*` -> Spanish; everything else -> English.
  static Locale resolveLocale(
    List<Locale>? locales,
    Iterable<Locale> supported,
  ) {
    final primary = (locales != null && locales.isNotEmpty)
        ? locales.first
        : null;
    if (isChineseLocale(primary)) return const Locale('zh');
    if (isSpanishLocale(primary)) return const Locale('es');
    return const Locale('en');
  }

  static AppStrings fromPreference(
    AppLanguage preference, {
    Locale? systemLocale,
  }) => switch (preference) {
    AppLanguage.zh => zh,
    AppLanguage.es => es,
    AppLanguage.en => en,
    AppLanguage.system => forLocale(systemLocale),
  };

  static AppStrings of(BuildContext context) {
    final controller = AppLanguageScope.maybeOf(context);
    final pref = controller?.preference ?? AppLanguage.system;
    if (pref == AppLanguage.zh) return zh;
    if (pref == AppLanguage.es) return es;
    if (pref == AppLanguage.en) return en;

    final localized = Localizations.of<AppStrings>(context, AppStrings);
    if (localized != null) return localized;

    final locale = Localizations.maybeLocaleOf(context);
    if (isChineseLocale(locale)) return zh;
    if (isSpanishLocale(locale)) return es;

    final platformLocale = View.maybeOf(context)?.platformDispatcher.locale;
    return forLocale(platformLocale);
  }

  /// Localized display title for built-in voices and style presets.
  /// Custom user-named roles always preserve the user's exact name.
  String voiceTitle(VoiceItem voice) {
    if (voice.isPlaceholder || voice.style?.custom == true) return voice.title;
    if (isZh) return voice.title;
    if (isEs) {
      return switch (voice.voiceId) {
        'natural' => 'Natural',
        'brisk' => 'Ágil',
        'fast_crisp' => 'Rápida y nítida',
        'calm_low' => 'Serena y grave',
        'warm_gentle' => 'Cálida y suave',
        _ => voice.title,
      };
    }
    return switch (voice.voiceId) {
      'natural' => 'Natural',
      'brisk' => 'Brisk',
      'fast_crisp' => 'Fast & Crisp',
      'calm_low' => 'Calm & Deep',
      'warm_gentle' => 'Warm & Gentle',
      _ => voice.title,
    };
  }

  String newRoleName(int index) => _pick(
    en: 'New Role $index',
    es: 'Nuevo rol $index',
    zh: '新角色 $index',
  );

  String copyRoleName(String original) {
    if (isZh) {
      return '${String.fromCharCodes(original.runes.take(20))} 副本';
    }
    if (isEs) {
      return '${String.fromCharCodes(original.runes.take(18))} copia';
    }
    return '${String.fromCharCodes(original.runes.take(19))} Copy';
  }

  String get customPassageTitle => _pick(
    en: 'Custom Excerpt',
    es: 'Texto personalizado',
    zh: '自定义试听',
  );

  // --- Voice Header ---
  String get npuActiveTooltip => _pick(
    en: 'Engine accelerated by NPU',
    es: 'Motor acelerado por NPU',
    zh: '当前引擎使用 NPU 加速',
  );
  String get cpuActiveTooltip => _pick(
    en: 'Engine running on CPU',
    es: 'Motor ejecutándose en CPU',
    zh: '当前引擎使用 CPU',
  );
  String get systemSettingsTooltip => _pick(
    en: 'Voice & system settings',
    es: 'Ajustes de voz y sistema',
    zh: '系统语音与息屏设置',
  );
  String get chooseRoleHint => _pick(
    en: 'Choose role',
    es: 'Elegir rol',
    zh: '选择角色',
  );
  String get chooseVoiceHint => _pick(
    en: 'Choose voice',
    es: 'Elegir voz',
    zh: '选择音色',
  );

  // --- Home & Player Controls ---
  String get missingModelDefaultError => _pick(
    en: 'No built-in model (.qtts) found',
    es: 'No se encontró el modelo (.qtts)',
    zh: '未找到内置模型文件（.qtts）',
  );

  String localizeEngineError(String? raw) {
    final trimmed = raw?.trim() ?? '';
    if (trimmed.isEmpty) return missingModelDefaultError;
    if (isZh) return trimmed;
    if (trimmed.contains('未找到内置模型文件') || trimmed.contains('未找到模型文件')) {
      return missingModelDefaultError;
    }
    return trimmed;
  }

  String missingModelNotice(String? rawError) {
    final msg = localizeEngineError(rawError);
    return _pick(
      en: '$msg · Install a model build or place .qtts in models/',
      es: '$msg · Instala un paquete de modelo o coloca .qtts en models/',
      zh: '$msg · 请安装含模型版本或放入 models/ 目录',
    );
  }

  // --- Model Selection Page (v4 cardless functionalist UI) ---
  String get modelSelectTitle => _pick(
    en: 'Select Model',
    es: 'Elegir modelo',
    zh: '选择模型',
  );
  String get modelSelectSubtitle => _pick(
    en: 'No model installed yet. Pick one to get started.',
    es: 'Aún no hay modelo instalado. Elige uno para empezar.',
    zh: '本机尚未安装模型，选好后即可开始使用。',
  );
  String get modelManageSubtitle => _pick(
    en: 'Switch or get on-device models.',
    es: 'Cambia u obtén modelos locales.',
    zh: '切换或获取本地模型。',
  );
  String get modelInstalledSection => _pick(
    en: 'Installed',
    es: 'Instalados',
    zh: '已安装',
  );
  String get modelAvailableSection => _pick(
    en: 'Models',
    es: 'Modelos',
    zh: '模型',
  );
  String get modelCapTts => _pick(
    en: 'Text to speech',
    es: 'Texto a voz',
    zh: '文字转语音',
  );
  String get modelCapVoiceClone => _pick(
    en: 'Voice cloning',
    es: 'Clonación de voz',
    zh: '音色克隆',
  );
  String get modelCapMusicGen => _pick(
    en: 'Music generation',
    es: 'Generación musical',
    zh: '音乐生成',
  );
  String get modelComingSoon => _pick(
    en: 'Coming soon',
    es: 'Próximamente',
    zh: '即将支持',
  );
  String get modelInstalledTag => _pick(
    en: 'Installed',
    es: 'Instalado',
    zh: '已安装',
  );
  String get modelActiveTag => _pick(
    en: 'Active',
    es: 'Activo',
    zh: '当前使用',
  );
  String get modelPendingRestartTag => _pick(
    en: 'Applies on restart',
    es: 'Aplica al reiniciar',
    zh: '重启生效',
  );
  String get modelGetAction => _pick(
    en: 'Get',
    es: 'Obtener',
    zh: '获取',
  );
  String get modelSourceTitle => _pick(
    en: 'Source',
    es: 'Origen',
    zh: '获取方式',
  );
  String get modelSourceCn => _pick(
    en: 'CN Mirror',
    es: 'Espejo CN',
    zh: '国内站',
  );
  String get modelSourceIntl => _pick(
    en: 'Global',
    es: 'Global',
    zh: '国际站',
  );
  String get modelSourceLocal => _pick(
    en: 'Local Folder',
    es: 'Carpeta local',
    zh: '本地文件夹',
  );
  String get modelSourceCnHint => _pick(
    en: 'ModelScope China · modelscope.cn',
    es: 'ModelScope China · modelscope.cn',
    zh: '魔搭中国版 modelscope.cn',
  );
  String get modelSourceIntlHint => _pick(
    en: 'Hugging Face · huggingface.co',
    es: 'Hugging Face · huggingface.co',
    zh: 'Hugging Face · huggingface.co',
  );
  String get modelSourceLocalHint => _pick(
    en: 'Pick a folder containing .bbpack or .qtts files, no network needed',
    es: 'Elige una carpeta con archivos .bbpack o .qtts sin conexión',
    zh: '选择手机中已有的 .bbpack 或 .qtts 文件夹，无需联网',
  );
  String get modelCtaCn => _pick(
    en: 'Download from CN Mirror',
    es: 'Descargar desde CN',
    zh: '从国内站下载',
  );
  String get modelCtaIntl => _pick(
    en: 'Download from Global',
    es: 'Descargar desde Global',
    zh: '从国际站下载',
  );
  String get modelCtaLocal => _pick(
    en: 'Choose Folder & Import',
    es: 'Elegir carpeta e importar',
    zh: '选择文件夹并导入',
  );
  String get modelImportFolderBtn => _pick(
    en: 'Import Model from Folder',
    es: 'Importar modelo desde carpeta',
    zh: '从本地文件夹导入模型',
  );
  String get modelRecheckLink => _pick(
    en: 'Already installed? Recheck',
    es: '¿Ya instalado? Comprobar',
    zh: '已安装模型包？重新检测',
  );
  String get modelRecheckingLabel => _pick(
    en: 'Checking…',
    es: 'Comprobando…',
    zh: '正在检测…',
  );
  String get modelDownloadingLabel => _pick(
    en: 'Downloading…',
    es: 'Descargando…',
    zh: '正在下载…',
  );
  String get modelCancelDownloadBtn => _pick(
    en: 'Cancel',
    es: 'Cancelar',
    zh: '取消下载',
  );
  String get modelImportingLabel => _pick(
    en: 'Importing…',
    es: 'Importando…',
    zh: '正在导入…',
  );
  String modelImportSuccessSnack(int count) => _pick(
    en: 'Imported $count model(s)',
    es: 'Se importaron $count modelo(s)',
    zh: '已导入 $count 个模型',
  );
  String get modelImportEmptySnack => _pick(
    en: 'No valid .bbpack or .qtts model found in that folder',
    es: 'No se encontró un modelo .bbpack o .qtts válido en esa carpeta',
    zh: '文件夹中未找到可用的 .bbpack 或 .qtts 模型',
  );
  String get modelImportFailedSnack => _pick(
    en: 'Model import failed. Check the file and retry.',
    es: 'Falló la importación. Verifica el archivo e inténtalo de nuevo.',
    zh: '导入模型失败，请确认文件完整后重试',
  );
  String get modelUpdateRequiredNotice => _pick(
    en: 'Update Bellbird app to use this model',
    es: 'Actualiza Bellbird para usar este modelo',
    zh: '需更新 Bellbird 主程序后使用',
  );
  String get modelVersionUnknownNotice => _pick(
    en: 'Unable to verify app version. Recheck or update Bellbird.',
    es: 'No se pudo verificar la versión de la app. Vuelve a comprobar o actualiza Bellbird.',
    zh: '无法确认当前应用版本，请重新检测或升级 Bellbird 主程序',
  );
  String get modelVersionRecheckBtn => _pick(
    en: 'Recheck app version',
    es: 'Comprobar versión',
    zh: '重新检测版本',
  );
  String get modelSourceUnpublishedNotice => _pick(
    en: 'Not published for this source yet. Switch source or import a local .bbpack.',
    es: 'Aún no publicado para este origen. Cambia de origen o importa un .bbpack local.',
    zh: '该来源暂未发布，请切换来源或本地导入 .bbpack',
  );
  String get modelDeleteTooltip => _pick(
    en: 'Delete model',
    es: 'Eliminar modelo',
    zh: '删除模型',
  );
  String get modelDeleteConfirmTitle => _pick(
    en: 'Delete model?',
    es: '¿Eliminar modelo?',
    zh: '删除模型？',
  );
  String modelDeleteConfirmBody(String name) => _pick(
    en: 'Remove "$name" from device storage to free space.',
    es: 'Elimina "$name" del almacenamiento para liberar espacio.',
    zh: '将从本机存储删除「$name」以释放空间。',
  );
  String get modelDeleteActiveWarning => _pick(
    en: 'This model is currently active. Removal takes effect after switching models or restarting.',
    es: 'Este modelo está activo. La eliminación surtirá efecto al cambiar o reiniciar.',
    zh: '该模型当前正在使用，删除将在切换模型或重启后生效。',
  );
  String get modelDeleteConfirmBtn => _pick(
    en: 'Delete',
    es: 'Eliminar',
    zh: '删除',
  );
  String get modelDeletedSnack => _pick(
    en: 'Model deleted',
    es: 'Modelo eliminado',
    zh: '已删除模型',
  );
  String get modelDeleteFailedSnack => _pick(
    en: 'Failed to delete model',
    es: 'No se pudo eliminar el modelo',
    zh: '删除模型失败',
  );
  String modelIncompatibleTag(String? reason) => switch (reason) {
    'APP_UPDATE_REQUIRED' => _pick(
      en: 'App update required',
      es: 'Requiere actualizar',
      zh: '需更新主程序',
    ),
    'ARCH_INCOMPATIBLE' => _pick(
      en: 'Chip incompatible',
      es: 'Chip incompatible',
      zh: '芯片不匹配',
    ),
    'UNTRUSTED_SIGNATURE' => _pick(
      en: 'Untrusted signature',
      es: 'Firma no confiable',
      zh: '签名不可信',
    ),
    _ => _pick(
      en: 'Incompatible',
      es: 'Incompatible',
      zh: '不兼容',
    ),
  };
  String modelErrorMessage(String? code, {bool isImport = false}) => switch (code) {
    'APP_UPDATE_REQUIRED' => modelUpdateRequiredNotice,
    'ARCH_INCOMPATIBLE' => _pick(
      en: 'This model does not match your device chip architecture.',
      es: 'Este modelo no coincide con la arquitectura del chip.',
      zh: '该模型与本机芯片架构不匹配',
    ),
    'UNTRUSTED_SIGNATURE' => _pick(
      en: 'Model package signature verification failed.',
      es: 'Falló la verificación de firma del paquete.',
      zh: '模型包签名校验未通过',
    ),
    'INSUFFICIENT_STORAGE' => _pick(
      en: 'Not enough storage space to install this model.',
      es: 'No hay suficiente espacio para instalar este modelo.',
      zh: '存储空间不足，请清理空间后重试',
    ),
    'FILE_TOO_LARGE' => _pick(
      en: 'Model file exceeds the allowed size limit.',
      es: 'El archivo excede el tamaño máximo permitido.',
      zh: '模型文件超出大小上限',
    ),
    'SHA256_MISMATCH' => _pick(
      en: 'Model integrity check (SHA-256) failed. Please retry.',
      es: 'Falló la comprobación de integridad (SHA-256). Reintenta.',
      zh: '文件完整性校验（SHA-256）失败，请重试',
    ),
    'CONFLICT_WITH_FILE' => _pick(
      en: 'A conflicting model file with the same name already exists.',
      es: 'Ya existe un archivo de modelo con el mismo nombre.',
      zh: '已存在同名冲突模型文件，请先删除后重试',
    ),
    'NO_QTTS_FOUND' => modelImportEmptySnack,
    _ => isImport ? modelImportFailedSnack : modelDownloadFailedSnack,
  };
  String get modelDownloadSuccessSnack => _pick(
    en: 'Model downloaded',
    es: 'Modelo descargado',
    zh: '模型下载完成',
  );
  String get modelDownloadFailedSnack => _pick(
    en: 'Download failed. Retry or switch source.',
    es: 'Error de descarga. Reintenta o cambia de origen.',
    zh: '下载失败，请稍后重试或切换来源',
  );
  String get modelSavedNeedsRestartSnack => _pick(
    en: 'Model file saved; restart or check chip compatibility',
    es: 'Archivo guardado; reinicia o revisa compatibilidad',
    zh: '模型文件已保存，请重启或检查芯片匹配',
  );
  String get modelSelectedRestartSnack => _pick(
    en: 'Selected as default model; restart app to switch',
    es: 'Modelo predeterminado elegido; reinicia para cambiar',
    zh: '已设为默认模型，重启应用后生效',
  );
  String get modelSelectedActiveSnack => _pick(
    en: 'Model switched',
    es: 'Modelo cambiado',
    zh: '已切换模型',
  );
  String get modelSelectFailedSnack => _pick(
    en: 'Could not select model. Check that the file exists.',
    es: 'No se pudo elegir el modelo. Verifica el archivo.',
    zh: '无法切换该模型，请确认文件存在',
  );
  String get modelGuideBrowserFallbackSnack => _pick(
    en: "Couldn't open browser — download link copied",
    es: 'No se pudo abrir el navegador; enlace copiado',
    zh: '未能打开系统浏览器，已复制下载链接',
  );
  String get modelGuideStillMissingSnack => _pick(
    en: 'No compatible model found yet. Check your installation.',
    es: 'Aún no se detecta un modelo compatible. Revisa la instalación.',
    zh: '仍未检测到可用模型，请确认已完成安装',
  );

  // --- Chipset Guidance (unsupported / detect_only / unknown) ---
  String get chipUnknownFallbackName => _pick(
    en: 'this chipset',
    es: 'este chip',
    zh: '当前设备芯片',
  );
  String get chipUnsupportedTitle => _pick(
    en: 'Chipset not yet supported',
    es: 'Chip aún no compatible',
    zh: '暂不支持此芯片',
  );
  String chipUnsupportedBody(String reason, String chip) => switch (reason) {
    'v69_no_w4a16' => _pick(
      en: 'This chipset ($chip) lacks native W4A16 NPU instructions required for on-device speech models. Downloads are disabled to avoid wasting 1.6 GB of data and storage.',
      es: 'Este chip ($chip) carece de instrucciones NPU W4A16 nativas necesarias para los modelos locales. La descarga está desactivada para evitar gastar 1.6 GB.',
      zh: '当前芯片（$chip）缺少原生 W4A16 NPU 指令，暂不支持运行端侧语音模型。已禁用下载，避免白耗 1.6 GB 流量与空间。',
    ),
    'mediatek_npu_closed' => _pick(
      en: 'The NPU on this chipset ($chip) is not open to third-party apps yet, so NPU acceleration cannot be enabled. We plan to support Dimensity flagships via a Vulkan GPU backend later.',
      es: 'La NPU de este chip ($chip) aún no está abierta a apps de terceros, por lo que no se puede activar la aceleración NPU. Planeamos añadir soporte mediante Vulkan GPU más adelante.',
      zh: '当前芯片（$chip）的 NPU 暂未向第三方应用开放，目前无法启用 NPU 加速。我们计划后续通过 Vulkan GPU 后端支持天玑旗舰芯片。',
    ),
    _ => _pick(
      en: 'Bellbird currently supports only Qualcomm Snapdragon NPUs with native W4A16 acceleration, not $chip. Downloads are disabled to avoid wasting 1.6 GB of data and storage.',
      es: 'Bellbird actualmente solo admite NPUs Qualcomm Snapdragon con aceleración W4A16 nativa, no $chip. La descarga está desactivada para evitar gastar 1.6 GB.',
      zh: 'Bellbird 当前仅支持具备原生 W4A16 加速的高通骁龙 NPU，暂不支持 $chip。已禁用下载，避免白耗 1.6 GB 流量与空间。',
    ),
  };
  String get chipDetectedLabel => _pick(
    en: 'Detected chip',
    es: 'Chip detectado',
    zh: '本机芯片',
  );
  String get chipSupportedRangeLabel => _pick(
    en: 'Supported range',
    es: 'Chips compatibles',
    zh: '当前支持范围',
  );
  String get chipSupportedRangeValue => _pick(
    en: 'Snapdragon 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)',
    es: 'Snapdragon 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)',
    zh: '骁龙 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)',
  );
  String get chipViewSupportedDevicesBtn => _pick(
    en: 'View supported devices & progress',
    es: 'Ver dispositivos compatibles y progreso',
    zh: '查看支持机型与适配进度',
  );
  String get chipRequestDeviceBtn => _pick(
    en: 'Request device support',
    es: 'Solicitar soporte para dispositivo',
    zh: '反馈机型需求',
  );
  String get chipDetectOnlyTitle => _pick(
    en: 'Chipset awaiting verification',
    es: 'Chip pendiente de verificación',
    zh: '芯片待适配验证',
  );
  String get chipUnknownTitle => _pick(
    en: 'Unrecognized chipset',
    es: 'Chip no reconocido',
    zh: '暂未识别本机芯片',
  );
  String chipDetectOnlyBody(String chip) => _pick(
    en: 'Detected $chip, pending real-device soc_id and NPU verification. Copy the brief hardware summary below, or run zero-permission Bellbird-Detect.apk to generate the full device report for GitHub.',
    es: 'Se detectó $chip, pendiente de verificación en dispositivo real. Copia el resumen abajo o usa Bellbird-Detect.apk (sin permisos) para generar el informe completo para GitHub.',
    zh: '已识别到 $chip，尚未完成实机 soc_id 与 NPU 验证。可复制下方脱敏硬件简报，或用零权限 Bellbird-Detect.apk 生成完整探测报告后前往 GitHub 提交。',
  );
  String get chipUnknownBody => _pick(
    en: 'Could not match this chipset to the supported list. Copy the brief hardware summary below, or run zero-permission Bellbird-Detect.apk to generate the full device report for GitHub.',
    es: 'No se pudo emparejar este chip con la lista compatible. Copia el resumen abajo o usa Bellbird-Detect.apk (sin permisos) para generar el informe completo para GitHub.',
    zh: '未能将本机芯片匹配到已适配列表。可复制下方脱敏硬件简报，或用零权限 Bellbird-Detect.apk 生成完整探测报告后前往 GitHub 提交。',
  );
  String get chipSanitizedInfoLabel => _pick(
    en: 'Sanitized hardware info (no IMEI / device ID / serial)',
    es: 'Info de hardware sanitizada (sin IMEI / ID / serie)',
    zh: '脱敏硬件信息（无 IMEI / 设备 ID / 序列号）',
  );
  String get chipCopyHardwareBtn => _pick(
    en: 'Copy sanitized hardware info',
    es: 'Copiar info sanitizada',
    zh: '复制脱敏硬件信息',
  );
  String get chipHardwareCopiedSnack => _pick(
    en: 'Sanitized hardware info copied',
    es: 'Info de hardware sanitizada copiada',
    zh: '已复制脱敏硬件信息',
  );
  String get chipSubmitReportBtn => _pick(
    en: 'Submit device report on GitHub',
    es: 'Enviar reporte en GitHub',
    zh: '前往 GitHub 提交设备报告',
  );
  String get chipDownloadDetectBtn => _pick(
    en: 'Download Bellbird-Detect.apk',
    es: 'Descargar Bellbird-Detect.apk',
    zh: '下载 Bellbird-Detect.apk',
  );
  String get chipLinkCopiedSnack => _pick(
    en: "Couldn't open browser — link copied",
    es: 'No se pudo abrir el navegador; enlace copiado',
    zh: '未能打开系统浏览器，已复制链接',
  );
  String chipManageUnsupportedNotice(String reason) => switch (reason) {
    'v69_no_w4a16' => _pick(
      en: 'This chipset lacks native W4A16 NPU instructions. Online model downloads are disabled.',
      es: 'Este chip carece de NPU W4A16 nativa. Las descargas en línea están desactivadas.',
      zh: '当前芯片缺少原生 W4A16 NPU 指令，已禁用在线下载模型包。',
    ),
    'mediatek_npu_closed' => _pick(
      en: 'MediaTek NPU is not open to third-party apps yet. Online model downloads are disabled.',
      es: 'La NPU de MediaTek aún no está abierta. Las descargas en línea están desactivadas.',
      zh: '天玑芯片 NPU 暂未向第三方应用开放，已禁用在线下载模型包。',
    ),
    _ => _pick(
      en: 'This chipset is not yet supported for NPU acceleration. Online downloads are disabled.',
      es: 'Este chip aún no admite aceleración NPU. Las descargas en línea están desactivadas.',
      zh: '当前芯片暂不支持 NPU 加速，已禁用在线下载模型包。',
    ),
  };
  String get chipManageNeedsAdaptationNotice => _pick(
    en: 'This chipset is awaiting verification. Online model downloads are disabled.',
    es: 'Este chip está pendiente de verificación. Las descargas en línea están desactivadas.',
    zh: '当前芯片尚未完成适配验证，已禁用在线下载模型包。',
  );
  String get chipManageViewDevicesLink => _pick(
    en: 'Supported devices ›',
    es: 'Dispositivos compatibles ›',
    zh: '查看支持机型 ›',
  );
  String get chipManageCopyHardwareLink => _pick(
    en: 'Copy hardware info ›',
    es: 'Copiar info ›',
    zh: '复制脱敏硬件信息 ›',
  );
  String get settingsModelsTitle => _pick(
    en: 'Models',
    es: 'Modelos',
    zh: '选择模型',
  );
  String get settingsModelsSubtitle => _pick(
    en: 'Switch, download, or import local models',
    es: 'Cambia, descarga o importa modelos locales',
    zh: '切换、下载或导入本地模型',
  );
  String get settingsBenchmarkTitle => _pick(
    en: 'Benchmark',
    es: 'Rendimiento',
    zh: '不服跑个分',
  );
  String get settingsBenchmarkSubtitle => _pick(
    en: 'Measure speed for the active model',
    es: 'Mide la velocidad del modelo activo',
    zh: '测测当前模型在本机的生成速度',
  );
  String get benchmarkTitle => _pick(
    en: 'Benchmark',
    es: 'Rendimiento',
    zh: '不服跑个分',
  );
  String get benchmarkIdleHeading => _pick(
    en: 'Measure this model on device',
    es: 'Mide este modelo en tu móvil',
    zh: '测试该模型在本机的速度',
  );
  String get benchmarkRtfDefinition => _pick(
    en: 'RTF (Real-Time Factor): seconds to generate 1 second of speech. Lower is faster. Uses the 5-second self-check for the current model only.',
    es: 'RTF (factor en tiempo real): segundos para generar 1 segundo de voz. Cuanto menor, más rápido. Usa la autocomprobación de 5 s solo para este modelo.',
    zh: 'RTF（实时率）：生成 1 秒语音需要多少秒，越小越快。复用 5 秒标准自检，结果仅代表当前模型。',
  );
  String get benchmarkIdleMeta => _pick(
    en: 'Takes about 5 seconds · Runs locally',
    es: 'Tarda unos 5 segundos · Solo en local',
    zh: '预计耗时约 5 秒 · 仅本机运行',
  );
  String get benchmarkStartBtn => _pick(
    en: 'Start Benchmark',
    es: 'Iniciar prueba',
    zh: '开始测试',
  );
  String get benchmarkRunning => _pick(
    en: 'Testing…',
    es: 'Probando…',
    zh: '正在测试…',
  );
  String get benchmarkRerunBtn => _pick(
    en: 'Run Again',
    es: 'Probar de nuevo',
    zh: '再测一次',
  );
  String get benchmarkCopyBtn => _pick(
    en: 'Copy Result',
    es: 'Copiar resultado',
    zh: '复制结果',
  );
  String get benchmarkCopiedSnack => _pick(
    en: 'Benchmark summary copied',
    es: 'Resumen copiado',
    zh: '已复制跑分结果',
  );
  String get benchmarkTierSmooth => _pick(
    en: 'Smooth',
    es: 'Fluido',
    zh: '流畅',
  );
  String get benchmarkTierMarginal => _pick(
    en: 'Marginal',
    es: 'Justo',
    zh: '勉强',
  );
  String get benchmarkTierSlow => _pick(
    en: 'Too slow',
    es: 'Lento',
    zh: '跟不上',
  );
  String get benchmarkTierSmoothDesc => _pick(
    en: 'Faster than playback',
    es: 'Más rápido que la lectura',
    zh: '生成快于播放',
  );
  String get benchmarkTierMarginalDesc => _pick(
    en: 'Close to real time',
    es: 'Cerca del tiempo real',
    zh: '接近实时速度',
  );
  String get benchmarkTierSlowDesc => _pick(
    en: 'May stall during playback',
    es: 'Puede entrecortarse',
    zh: '可能出现卡顿',
  );
  String benchmarkResultExplain(String rtfText) => _pick(
    en: 'Generates 1 second of speech in $rtfText seconds. Lower is faster.',
    es: 'Genera 1 segundo de voz en $rtfText segundos. Menor es más rápido.',
    zh: '生成 1 秒语音仅需 $rtfText 秒，越小越快。',
  );
  String get benchmarkTtfaLabel => _pick(
    en: 'First Audio (TTFA)',
    es: 'Primer audio (TTFA)',
    zh: '首包延迟（TTFA）',
  );
  String get benchmarkBackendLabel => _pick(
    en: 'Acceleration Backend',
    es: 'Motor de aceleración',
    zh: '加速后端',
  );
  String get benchmarkBackendNpu => _pick(
    en: 'NPU Enabled',
    es: 'NPU activa',
    zh: 'NPU 已启用',
  );
  String get benchmarkBackendCpu => _pick(
    en: 'CPU Only',
    es: 'Solo CPU',
    zh: '仅 CPU',
  );
  String get benchmarkBackendUnknown => _pick(
    en: 'Unknown',
    es: 'Desconocido',
    zh: '未知',
  );
  String get benchmarkNoModelLabel => _pick(
    en: 'Current model',
    es: 'Modelo actual',
    zh: '当前模型',
  );
  String get benchmarkNotTested => _pick(
    en: 'Not tested',
    es: 'Sin probar',
    zh: '未跑分',
  );
  String get benchmarkTriggerAction => _pick(
    en: 'Benchmark',
    es: 'Probar',
    zh: '跑分',
  );
  String get benchmarkSwitchToModelBtn => _pick(
    en: 'Switch to this model to benchmark',
    es: 'Cambiar a este modelo para probar',
    zh: '切换此模型以跑分',
  );
  String get benchmarkSwitchPickerTitle => _pick(
    en: 'Select model to benchmark',
    es: 'Elegir modelo a probar',
    zh: '选择要测试的模型',
  );
  String get benchmarkInactiveHint => _pick(
    en: 'Currently running a different model. Switch to this model first to run a live benchmark.',
    es: 'Actualmente se ejecuta otro modelo. Cambia primero a este modelo para probarlo.',
    zh: '当前正在运行其他模型，需先切换到此模型才能实测。',
  );
  String get benchmarkBusyError => _pick(
    en: 'A self-check or benchmark is already running.',
    es: 'Ya hay una prueba en curso.',
    zh: '正在执行自检或跑分，请稍候再试。',
  );
  String get benchmarkNotReadyError => _pick(
    en: 'No ready model to benchmark.',
    es: 'No hay ningún modelo listo para probar.',
    zh: '当前没有可测试的就绪模型。',
  );
  String get benchmarkCancelledError => _pick(
    en: 'Benchmark cancelled.',
    es: 'Prueba cancelada.',
    zh: '测试已取消。',
  );
  String get benchmarkFailedError => _pick(
    en: 'Benchmark failed. Please try again.',
    es: 'La prueba falló. Inténtalo de nuevo.',
    zh: '测试失败，请重试。',
  );

  String get preparingVoice => _pick(
    en: 'Preparing voice',
    es: 'Preparando voz',
    zh: '正在准备声音',
  );
  String get playbackFailed => _pick(
    en: 'Playback failed',
    es: 'Error de reproducción',
    zh: '暂时无法播放',
  );
  String get diagnostics => _pick(
    en: 'Diagnostics',
    es: 'Diagnóstico',
    zh: '诊断报告',
  );
  String get diagnosticsHint => _pick(
    en: 'Review before sharing',
    es: 'Revisa antes de compartir',
    zh: '先预览，再决定是否分享',
  );
  String get localOnly => _pick(
    en: 'Generated on this device',
    es: 'Generado en este dispositivo',
    zh: '仅在本机生成',
  );
  String get diagnosticsPrivacy => _pick(
    en: 'Stats only. No text, audio, voice names or device IDs. No uploads.',
    es: 'Solo estadísticas. Sin texto, audio, nombres de voz ni IDs del dispositivo. Sin envíos automáticos.',
    zh: '仅含状态和统计，无正文、音频、音色名或设备标识。不会自动上传。',
  );
  String get diagnosticsClipboard => _pick(
    en: 'Copy uses your clipboard. GitHub opens a blank issue. You choose what to paste.',
    es: 'Copiar usa el portapapeles. GitHub abre un reporte vacío; tú eliges qué pegar.',
    zh: '复制会写入系统剪贴板。打开 GitHub 不会自动填写报告。',
  );
  String get runSelfCheck => _pick(
    en: 'Run 5s Self-Check',
    es: 'Ejecutar autoprueba de 5 s',
    zh: '运行 5 秒标准自检',
  );
  String get selfCheckRunning => _pick(
    en: 'Running…',
    es: 'Ejecutando…',
    zh: '正在自检…',
  );
  String selfCheckSummary(SelfCheckVerdict verdict) => switch (verdict) {
    SelfCheckVerdict.healthy => _pick(
      en: 'Self-check passed',
      es: 'Autoprueba superada',
      zh: '标准自检通过',
    ),
    SelfCheckVerdict.subgraphAnomaly => _pick(
      en: 'Model computation anomaly',
      es: 'Anomalía de cálculo del modelo',
      zh: '模型计算异常',
    ),
    SelfCheckVerdict.anchorFailed ||
    SelfCheckVerdict.anchorContaminated => _pick(
      en: 'Voice anchor issue',
      es: 'Problema con el ancla de voz',
      zh: '音色锚点异常',
    ),
    SelfCheckVerdict.streamBoundaryArtifact => _pick(
      en: 'Audio jump at a block boundary',
      es: 'Salto de audio entre bloques',
      zh: '检测到音频接缝突变',
    ),
    SelfCheckVerdict.pcmAnomaly => _pick(
      en: 'Audio output anomaly',
      es: 'Anomalía en la salida de audio',
      zh: '输出音频异常',
    ),
    SelfCheckVerdict.slowOrFallback => _pick(
      en: 'Slow synthesis or fallback',
      es: 'Síntesis lenta o ruta de respaldo',
      zh: '合成较慢或使用了回退路径',
    ),
    SelfCheckVerdict.engineNotReady => _pick(
      en: 'Engine unavailable',
      es: 'Motor no disponible',
      zh: '引擎尚未就绪',
    ),
    SelfCheckVerdict.synthesisFailed ||
    SelfCheckVerdict.incomplete => selfCheckFailed,
  };
  String get selfCheckHint => _pick(
    en: 'Fixed public text and built-in voice. Only the test clip can be saved.',
    es: 'Texto público fijo y voz integrada. Solo se puede guardar el clip de prueba.',
    zh: '固定公开文本和内置音色。可单独导出自检音频。',
  );
  String get selfCheckFailed => _pick(
    en: 'Check incomplete. Try again later.',
    es: 'Prueba incompleta. Inténtalo más tarde.',
    zh: '自检未完成，请稍后重试',
  );
  String get exportSelfCheck => _pick(
    en: 'Save test WAV',
    es: 'Guardar WAV de prueba',
    zh: '导出自检 WAV',
  );
  String get selfCheckSaved => _pick(
    en: 'Test WAV saved',
    es: 'WAV de prueba guardado',
    zh: '已保存自检 WAV',
  );
  String get selfCheckSaveFailed => _pick(
    en: 'Could not save test WAV',
    es: 'No se pudo guardar el WAV de prueba',
    zh: '无法保存自检 WAV',
  );
  String get copyReport => _pick(
    en: 'Copy report',
    es: 'Copiar informe',
    zh: '复制报告',
  );
  String get openIssue => _pick(
    en: 'Open GitHub Issues',
    es: 'Abrir incidencias en GitHub',
    zh: '打开 GitHub 议题页',
  );
  String get reportCopied => _pick(
    en: 'Report copied',
    es: 'Informe copiado',
    zh: '报告已复制',
  );
  String get reportFailed => _pick(
    en: 'Report unavailable',
    es: 'Informe no disponible',
    zh: '暂时无法生成报告',
  );
  String get copyFailed => _pick(
    en: 'Could not copy the report',
    es: 'No se pudo copiar el informe',
    zh: '复制失败，请重试',
  );
  String get issueFailed => _pick(
    en: 'Could not open GitHub',
    es: 'No se pudo abrir GitHub',
    zh: '无法打开 GitHub',
  );

  String get voicesUnavailable => _pick(
    en: 'Could not load voices.',
    es: 'No se pudieron cargar las voces.',
    zh: '暂时无法加载音色',
  );

  String get retry => _pick(en: 'Retry', es: 'Reintentar', zh: '重试');
  String get systemTtsEnabledShort => _pick(
    en: 'Enabled',
    es: 'Activado',
    zh: '已设置',
  );
  String get systemTtsEnabledSemantics => _pick(
    en: 'Bellbird is set as system TTS engine',
    es: 'Bellbird es el motor TTS del sistema',
    zh: '已将 Bellbird 设为手机朗读引擎',
  );
  String get setupPromptEnable => _pick(
    en: 'Set as system TTS',
    es: 'Usar como TTS del sistema',
    zh: '设为手机朗读引擎',
  );
  String get setupPromptResume => _pick(
    en: 'Finish TTS setup',
    es: 'Completar ajuste de TTS',
    zh: '继续设置朗读引擎',
  );
  String get setupPromptUnknown => _pick(
    en: 'Not verified · Recheck',
    es: 'Sin verificar · Comprobar',
    zh: '未能确认 · 重新检测',
  );
  String get editAuditionTextTooltip => _pick(
    en: 'Edit audition text',
    es: 'Editar texto de prueba',
    zh: '编辑试听文本',
  );
  String get cancelPreviewLabel => _pick(
    en: 'Cancel preview',
    es: 'Cancelar prueba',
    zh: '取消试听',
  );
  String get pausePreviewLabel => _pick(
    en: 'Pause preview',
    es: 'Pausar prueba',
    zh: '暂停试听',
  );
  String get startPreviewLabel => _pick(
    en: 'Play preview',
    es: 'Reproducir prueba',
    zh: '开始试听',
  );
  String get prevRoleLabel => _pick(
    en: 'Previous role',
    es: 'Rol anterior',
    zh: '上一个角色',
  );
  String get prevVoiceLabel => _pick(
    en: 'Previous voice',
    es: 'Voz anterior',
    zh: '上一个音色',
  );
  String get nextRoleLabel => _pick(
    en: 'Next role',
    es: 'Siguiente rol',
    zh: '下一个角色',
  );
  String get nextVoiceLabel => _pick(
    en: 'Next voice',
    es: 'Siguiente voz',
    zh: '下一个音色',
  );
  String get switchRoleTooltip => _pick(
    en: 'Switch role',
    es: 'Cambiar rol',
    zh: '切换角色',
  );
  String get switchVoiceTooltip => _pick(
    en: 'Switch voice',
    es: 'Cambiar voz',
    zh: '切换音色',
  );

  String get switchVoiceFailedSnack => _pick(
    en: "Couldn't switch voice. Please retry.",
    es: 'No se pudo cambiar la voz. Reintenta.',
    zh: '未能切换音色，请重试',
  );
  String get updateRoleFailedSnack => _pick(
    en: "Couldn't update role. Please retry.",
    es: 'No se pudo actualizar el rol. Reintenta.',
    zh: '角色更新失败，请重试',
  );

  // --- Reading Settings Sheet ---
  String get voiceSettingsTitle => _pick(
    en: 'Voice Settings',
    es: 'Ajustes de voz',
    zh: '语音设置',
  );
  String get openAppInfoFallbackSnack => _pick(
    en: "Couldn't open settings. Find Bellbird in system App Info.",
    es: 'No se pudo abrir. Busca Bellbird en Información de la app.',
    zh: '无法打开，请在系统设置中查找 Bellbird 的应用信息',
  );
  String get systemTtsEngineTitle => _pick(
    en: 'System TTS Engine',
    es: 'Motor TTS del sistema',
    zh: '手机朗读引擎',
  );
  String get systemTtsSelectAction => _pick(
    en: 'Select',
    es: 'Elegir',
    zh: '选择引擎',
  );
  String get systemTtsRecheckAction => _pick(
    en: 'Recheck',
    es: 'Comprobar',
    zh: '重新检测',
  );
  String get systemTtsSubtitleEnabled => _pick(
    en: 'Currently using Bellbird',
    es: 'Usando Bellbird actualmente',
    zh: '当前使用 Bellbird',
  );
  String get systemTtsSubtitleDisabled => _pick(
    en: 'Select Bellbird to read in reader apps',
    es: 'Elige Bellbird para escuchar en apps de lectura',
    zh: '选择 Bellbird，在阅读应用中听书',
  );
  String get systemTtsSubtitleUnknown => _pick(
    en: 'Unable to verify the active system TTS engine',
    es: 'No se puede verificar el motor TTS activo',
    zh: '暂时无法确认系统使用的朗读引擎',
  );
  String get viewSetupSteps => _pick(
    en: 'View setup steps',
    es: 'Ver pasos de configuración',
    zh: '查看设置步骤',
  );
  String get lockScreenSectionTitle => _pick(
    en: 'Playback stops when screen locks?',
    es: '¿Se detiene al bloquear la pantalla?',
    zh: '锁屏后朗读中断？',
  );
  String get batterySettingsTitle => _pick(
    en: 'Battery settings',
    es: 'Ajustes de batería',
    zh: '电池设置',
  );
  String get batterySettingsSubtitle => _pick(
    en: 'Unrestrict background battery usage',
    es: 'Quita restricciones de batería en segundo plano',
    zh: '检查 Bellbird 的后台耗电限制',
  );
  String get autoStartTitle => _pick(
    en: 'Background autostart',
    es: 'Inicio en segundo plano',
    zh: '后台自启动',
  );
  String get autoStartSubtitle => _pick(
    en: 'Allow reader apps to wake Bellbird',
    es: 'Permite que las apps de lectura activen Bellbird',
    zh: '允许阅读应用唤醒 Bellbird',
  );
  String get languageSectionTitle => _pick(
    en: 'Language',
    es: 'Idioma',
    zh: '界面语言',
  );
  String get languageSystemLabel => _pick(
    en: 'System',
    es: 'Sistema',
    zh: '跟随系统',
  );

  // --- Reading Setup Guide ---
  String get guideTitleFailed => _pick(
    en: "Couldn't open settings",
    es: 'No se pudieron abrir los ajustes',
    zh: '无法打开设置',
  );
  String get guideTitleManual => _pick(
    en: 'Find TTS settings manually',
    es: 'Buscar ajustes de TTS',
    zh: '手动查找朗读设置',
  );
  String get guideTitleDefault => _pick(
    en: 'Use Bellbird for system TTS',
    es: 'Usar Bellbird como TTS',
    zh: '让手机用 Bellbird 朗读',
  );
  String get guideSubtitleFailed => _pick(
    en: 'Follow the steps below manually, or try again.',
    es: 'Sigue estos pasos manualmente o inténtalo de nuevo.',
    zh: '可以按以下步骤手动设置，或重新尝试。',
  );
  String get guideSubtitleManual => _pick(
    en: "Couldn't open TTS settings directly. Search in Settings.",
    es: 'No se pudo abrir TTS directamente. Búscalo en Ajustes.',
    zh: '未能直达朗读设置，请在系统设置中搜索。',
  );
  String get guideSubtitleDefault => _pick(
    en: 'Apps using system TTS will read with the selected voice.',
    es: 'Las apps con TTS del sistema usarán la voz seleccionada.',
    zh: '支持系统语音的应用可使用当前音色。',
  );
  String get guideStepSearchTitle => _pick(
    en: 'Search "Text-to-speech"',
    es: 'Busca «Texto a voz»',
    zh: '搜索「文字转语音」',
  );
  String get guideStepSearchDesc => _pick(
    en: 'Open system Settings and search for it',
    es: 'Abre los Ajustes del teléfono y búscalo',
    zh: '打开手机设置，在搜索框输入关键词',
  );
  String get guideStepPreferredTitle => _pick(
    en: 'Tap "Preferred engine"',
    es: 'Toca «Motor preferido»',
    zh: '找到「首选引擎」',
  );
  String get guideStepPreferredDesc => _pick(
    en: "In your phone's Text-to-speech settings",
    es: 'En los ajustes de Texto a voz del teléfono',
    zh: '在手机的「文字转语音」设置中查找',
  );
  String get guideStepSelectTitle => _pick(
    en: 'Select Bellbird',
    es: 'Selecciona Bellbird',
    zh: '选择 Bellbird',
  );
  String get guideStepSelectDesc => _pick(
    en: 'Confirm the prompt, then return here',
    es: 'Confirma el aviso y vuelve aquí',
    zh: '按系统提示确认，返回这里查看结果',
  );
  String get guideStepReaderTitle => _pick(
    en: 'Return to your reader app',
    es: 'Vuelve a tu app de lectura',
    zh: '回到阅读应用',
  );
  String get guideStepReaderDesc => _pick(
    en: 'Choose system TTS in its read-aloud settings',
    es: 'Elige el TTS del sistema en lectura en voz alta',
    zh: '在朗读设置中选择系统语音',
  );
  String get guideActionManual => _pick(
    en: 'Open System Settings',
    es: 'Abrir ajustes del sistema',
    zh: '打开系统设置首页',
  );
  String get guideActionDefault => _pick(
    en: 'Open TTS Settings',
    es: 'Abrir ajustes de TTS',
    zh: '前往系统设置',
  );

  // --- Excerpt Editor Sheet ---
  String get excerptSheetTitle => _pick(
    en: 'Audition Text',
    es: 'Texto de prueba',
    zh: '试听文本',
  );
  String get excerptInputHint => _pick(
    en: 'Type or paste text',
    es: 'Escribe o pega un texto',
    zh: '输入或粘贴文字',
  );
  String get excerptPreviewAction => _pick(
    en: 'Preview',
    es: 'Escuchar',
    zh: '试听',
  );
  String get curatedPassagesTitle => _pick(
    en: 'Curated Passages',
    es: 'Fragmentos seleccionados',
    zh: '精选片段',
  );

  // --- Voice List Sheet ---
  String get selectVoiceTitle => _pick(
    en: 'Select Voice',
    es: 'Elegir voz',
    zh: '选择音色',
  );
  String get selectRoleTitle => _pick(
    en: 'Select Role',
    es: 'Elegir rol',
    zh: '选择角色',
  );
  String get createRoleAction => _pick(en: 'New', es: 'Nuevo', zh: '新建');
  String get myRolesSection => _pick(
    en: 'My Roles',
    es: 'Mis roles',
    zh: '我的角色',
  );
  String get builtinStylesSection => _pick(
    en: 'Built-in Styles',
    es: 'Estilos integrados',
    zh: '内置风格',
  );
  String manageRoleTooltip(String title) => _pick(
    en: 'Manage $title',
    es: 'Gestionar $title',
    zh: '管理$title',
  );
  String get voiceRowPauseHint => _pick(en: 'Pause', es: 'Pausar', zh: '暂停');
  String get voiceRowPlayHint => _pick(
    en: 'Play',
    es: 'Reproducir',
    zh: '播放',
  );
  String get voiceRowSwitchAndPlayHint => _pick(
    en: 'Select and play',
    es: 'Elegir y reproducir',
    zh: '切换并播放',
  );

  // --- Role Menu & Confirmation ---
  String get roleLockedTimbre => _pick(
    en: 'Locked custom timbre',
    es: 'Timbre personalizado fijado',
    zh: '已锁定专属音色',
  );
  String get roleLinkedReference => _pick(
    en: 'Reference voice linked',
    es: 'Voz de referencia vinculada',
    zh: '已绑定参考声音',
  );
  String get roleOriginalVoice => _pick(
    en: 'Original voice',
    es: 'Voz original',
    zh: '沿用原声',
  );
  String get roleActionEdit => _pick(
    en: 'Edit role',
    es: 'Editar rol',
    zh: '编辑角色',
  );
  String get roleActionDuplicate => _pick(
    en: 'Duplicate role',
    es: 'Duplicar rol',
    zh: '复制为新角色',
  );
  String get roleActionDelete => _pick(
    en: 'Delete role',
    es: 'Eliminar rol',
    zh: '删除角色',
  );
  String deleteRoleConfirmTitle(String title) => _pick(
    en: 'Delete "$title"?',
    es: '¿Eliminar «$title»?',
    zh: '删除「$title」？',
  );
  String deleteRoleConfirmDetail(bool active) => _pick(
    en: active
        ? 'Will switch back to "Natural". This cannot be undone.'
        : 'This cannot be undone.',
    es: active
        ? 'Volverá a «Natural». Esta acción no se puede deshacer.'
        : 'Esta acción no se puede deshacer.',
    zh: active ? '将切回「标准自然」。删除后无法恢复。' : '删除后无法恢复。',
  );
  String get deleteAction => _pick(en: 'Delete', es: 'Eliminar', zh: '删除');
  String get cancelAction => _pick(en: 'Cancel', es: 'Cancelar', zh: '取消');

  // --- Role Editor ---
  String get backTooltip => _pick(en: 'Back', es: 'Atrás', zh: '返回');
  String get editRoleTitle => _pick(
    en: 'Edit Role',
    es: 'Editar rol',
    zh: '编辑角色',
  );
  String get newRoleTitle => _pick(
    en: 'New Role',
    es: 'Nuevo rol',
    zh: '新建角色',
  );
  String get savingSemantics => _pick(
    en: 'Saving',
    es: 'Guardando',
    zh: '保存中',
  );
  String get saveAction => _pick(en: 'Save', es: 'Guardar', zh: '保存');
  String get roleNameHint => _pick(en: 'Name', es: 'Nombre', zh: '名称');
  String get rolePromptDesignHint => _pick(
    en: 'Describe voice, mood, or pace',
    es: 'Describe voz, tono o ritmo',
    zh: '描述声音、情绪或语速',
  );
  String get rolePromptCloneHint => _pick(
    en: 'Add tone or pace (optional)',
    es: 'Añade tono o ritmo (opcional)',
    zh: '补充语气或语速（可选）',
  );
  String get roleGuideDesignFormula => _pick(
    en: 'Voice · mood · pace',
    es: 'Voz · tono · ritmo',
    zh: '音色 · 情绪 · 语速',
  );
  String get roleGuideCloneFormula => _pick(
    en: 'Voice locked · tap to adjust tone',
    es: 'Voz fijada · toca para ajustar el tono',
    zh: '原声已锁定 · 轻点微调腔调',
  );
  List<String> get roleDesignExamples => switch (languageCode) {
    'zh' => const [
      '年轻甜美少女，嗓音清脆软萌，轻快俏皮',
      '沉稳中年男声，低沉磁性，语速舒缓',
      '青年女声，清亮自然，语速偏快利落',
      '温润青年男声，吐字柔和，停顿自然',
      '低沉女声，语速缓慢，带一点悬疑感',
      '年长男声，略带沙哑，像在讲旧故事',
      '明亮男声，节奏轻快，略带笑意',
      '中年女声，温暖沉静，像深夜电台主持人',
      '清冷女声，吐字干净，情绪克制',
    ],
    'es' => const [
      'Mujer joven, alegre y clara',
      'Hombre maduro, grave y sereno',
      'Mujer nítida, ágil y clara',
      'Hombre joven, suave y pausado',
      'Mujer grave, lenta y misteriosa',
      'Narrador mayor, algo ronco',
      'Hombre alegre, tono juguetón',
      'Locutora cálida de radio nocturna',
      'Mujer serena, dicción precisa',
    ],
    _ => const [
      'Young female, bright, playful',
      'Mature male, deep, calm pace',
      'Crisp female, brisk, clear',
      'Young man, soft with gentle pauses',
      'Deep female voice, slow and mysterious',
      'Older storyteller, slightly raspy',
      'Bright male voice, playful rhythm',
      'Warm female late-night radio host',
      'Cool female voice, measured diction',
    ],
  };
  List<String> get roleCloneExamples => switch (languageCode) {
    'zh' => const ['语速很快，紧凑利落', '语速偏快，语调轻快上扬', '温柔舒缓，娓娓道来'],
    'es' => const [
      'Ritmo rápido, firme y nítido',
      'Algo ágil, tono luminoso',
      'Cálida, suave y pausada',
    ],
    _ => const [
      'Fast pace, crisp and tight',
      'Slightly brisk, bright tone',
      'Warm, gentle, unhurried',
    ],
  };
  String get roleValidationInvalidPrompt => _pick(
    en: 'Describe the speaking style in words',
    es: 'Describe el estilo de habla con palabras',
    zh: '请用文字描述说话风格',
  );
  String get roleValidationNameTooLong => _pick(
    en: 'Name can be at most ${RoleLimits.maxNameChars} characters',
    es: 'El nombre admite hasta ${RoleLimits.maxNameChars} caracteres',
    zh: '名称最多 ${RoleLimits.maxNameChars} 个字',
  );
  String get roleValidationPromptTooLong => _pick(
    en: 'Style prompt can be at most ${RoleLimits.maxPromptChars} characters',
    es: 'El estilo admite hasta ${RoleLimits.maxPromptChars} caracteres',
    zh: '说话风格最多 ${RoleLimits.maxPromptChars} 个字',
  );
  String get roleValidationDuplicateName => _pick(
    en: 'This name is already in use',
    es: 'Este nombre ya está en uso',
    zh: '这个名称已被使用',
  );
  String get roleValidationMaxRoles => _pick(
    en: 'Limit of ${RoleLimits.maxCustomRoles} roles reached. Delete one first.',
    es: 'Límite de ${RoleLimits.maxCustomRoles} roles alcanzado. Elimina uno primero.',
    zh: '已保存 ${RoleLimits.maxCustomRoles} 个角色，请先删除不再使用的角色',
  );
  String get discardChangesTitle => _pick(
    en: 'Discard changes?',
    es: '¿Descartar cambios?',
    zh: '放弃修改？',
  );
  String get discardChangesDetail => _pick(
    en: 'Unsaved changes will be lost.',
    es: 'Se perderán los cambios sin guardar.',
    zh: '未保存的内容会丢失。',
  );
  String get discardAction => _pick(en: 'Discard', es: 'Descartar', zh: '放弃');
  String get saveRoleFailedError => _pick(
    en: "Couldn't save. Your edits are kept — please retry.",
    es: 'No se pudo guardar. Tus cambios siguen aquí; reintenta.',
    zh: '没有保存成功，内容已保留，请重试',
  );
  String get editLineTitle => _pick(
    en: 'Edit Line',
    es: 'Cambiar frase',
    zh: '换一句',
  );
  String get editLineHint => _pick(
    en: 'Enter a line to preview',
    es: 'Escribe una frase de prueba',
    zh: '输入朗读句子',
  );
  String get doneAction => _pick(en: 'Done', es: 'Listo', zh: '完成');
  String get referenceAudioTitle => _pick(
    en: 'Reference Audio',
    es: 'Audio de referencia',
    zh: '参考声音',
  );
  String get retrimAction => _pick(
    en: 'Trim again',
    es: 'Recortar de nuevo',
    zh: '重新截取',
  );
  String get replaceFileAction => _pick(
    en: 'Choose another file',
    es: 'Elegir otro archivo',
    zh: '更换文件',
  );
  String get importAnchorAction => _pick(
    en: 'Import WAV anchor',
    es: 'Importar WAV',
    zh: '导入标准音源',
  );
  String get importAnchorFailedError => _pick(
    en: 'Invalid WAV anchor (requires mono 16-bit WAV ≤10 s).',
    es: 'Archivo WAV no válido (WAV mono 16 bits ≤10 s).',
    zh: '无法导入：仅支持单声道 16-bit、≤10 秒的标准 WAV 音源。',
  );
  String get roleActionExportAnchor => _pick(
    en: 'Export WAV anchor',
    es: 'Exportar WAV',
    zh: '导出标准音源 (.wav)',
  );
  String get exportAnchorSuccessSnack => _pick(
    en: 'WAV voice anchor exported.',
    es: 'Ancla WAV exportada.',
    zh: '标准音源 (.wav) 已导出。',
  );
  String get exportAnchorFailedSnack => _pick(
    en: 'Failed to export WAV anchor.',
    es: 'No se pudo exportar el WAV.',
    zh: '导出标准音源失败，请稍后重试。',
  );
  String get recordVoiceAction => _pick(
    en: 'Record voice',
    es: 'Grabar voz',
    zh: '录制声音',
  );
  String get rerecordVoiceAction => _pick(
    en: 'Record again',
    es: 'Grabar de nuevo',
    zh: '重新录制',
  );
  String get recordingInProgressLabel => _pick(
    en: 'Recording',
    es: 'Grabando',
    zh: '正在录音',
  );
  String get recordingHintLine => _pick(
    en: 'Read for 3–10 s: “The evening breeze feels calm and clear.”',
    es: 'Lee 3–10 s: «La brisa de la tarde es suave y serena.»',
    zh: '自然读 3–10 秒：「今天风很轻，适合慢慢读完一本书。」',
  );
  String get recordingConsentNote => _pick(
    en: 'Offline · Own or authorized voice only',
    es: 'Sin conexión · Solo tu voz o con permiso',
    zh: '本地离线 · 仅限本人或已授权声音',
  );
  String get recordingMinDurationHint => _pick(
    en: 'Keep speaking…',
    es: 'Sigue hablando…',
    zh: '再说一会儿…',
  );
  String get recordingFinishAndCloneAction => _pick(
    en: 'Done & clone',
    es: 'Listo y clonar',
    zh: '完成并克隆',
  );
  String get recordingCloningLabel => _pick(
    en: 'Cloning your voice…',
    es: 'Clonando tu voz…',
    zh: '正在提取音色…',
  );
  String get recordingDefaultClipName => _pick(
    en: 'Local recording',
    es: 'Grabación local',
    zh: '本地录音',
  );
  String get recordingPermissionDeniedError => _pick(
    en: 'Microphone permission is required to record your voice.',
    es: 'Se necesita permiso de micrófono para grabar tu voz.',
    zh: '需要麦克风权限才能录制声音',
  );
  String get openSettingsAction => _pick(
    en: 'Open Settings',
    es: 'Abrir ajustes',
    zh: '前往设置',
  );
  String get recordingNoSpeechError => _pick(
    en: 'Recording is too short or quiet. Move closer and try again.',
    es: 'La grabación es muy corta o baja. Acércate e inténtalo de nuevo.',
    zh: '声音太短或太轻，请靠近麦克风重试',
  );
  String get recordingFailedError => _pick(
    en: 'Could not record audio. Check microphone access and try again.',
    es: 'No se pudo grabar. Comprueba el micrófono e inténtalo de nuevo.',
    zh: '录音失败，请检查麦克风后重试',
  );
  String get importLoadingLabel => _pick(
    en: 'Loading…',
    es: 'Cargando…',
    zh: '正在读取…',
  );
  String get importAudioVideoLabel => _pick(
    en: 'Import video or audio',
    es: 'Importar video o audio',
    zh: '导入视频或音频',
  );
  String get replaceReferenceLabel => _pick(
    en: 'Replace reference audio',
    es: 'Cambiar audio de referencia',
    zh: '更换参考声音',
  );
  String get savedVoiceLabel => _pick(
    en: 'Saved voice',
    es: 'Voz guardada',
    zh: '已保存的声音',
  );
  String clipDurationLabel(String seconds) => _pick(
    en: '  ${seconds}s',
    es: '  $seconds s',
    zh: '  $seconds 秒',
  );
  String get removeReferenceTooltip => _pick(
    en: 'Remove reference audio',
    es: 'Quitar audio de referencia',
    zh: '移除参考声音',
  );
  String get removeReferenceTitle => _pick(
    en: 'Remove reference audio?',
    es: '¿Quitar audio de referencia?',
    zh: '移除参考声音？',
  );
  String get removeReferenceDetail => _pick(
    en: 'Keep name & style and switch to the built-in voice.',
    es: 'Conserva el nombre y estilo con la voz integrada.',
    zh: '保留名称和描述，改用内置音色。',
  );
  String get removeAction => _pick(en: 'Remove', es: 'Quitar', zh: '移除');
  String get importNoSpeechError => _pick(
    en: 'Choose a longer, clearer speech clip',
    es: 'Elige un clip de voz más largo y claro',
    zh: '请选一段更长、更清晰的人声',
  );
  String get importReadFailedError => _pick(
    en: "Couldn't read audio. Pick an audio or video file with speech.",
    es: 'No se pudo leer el audio. Elige un audio o video con voz.',
    zh: '无法读取声音，请选择带声音的视频或音频',
  );
  String get rolePreviewFailedHint => _pick(
    en: 'Playback failed — tap waveform to retry',
    es: 'Error al reproducir: toca la onda para reintentar',
    zh: '暂时无法播放，轻点波形重试',
  );

  // --- Voice Ribbon ---
  String get cancelGenerationLabel => _pick(
    en: 'Cancel generation',
    es: 'Cancelar generación',
    zh: '取消生成',
  );
  String get pausePlaybackLabel => _pick(
    en: 'Pause playback',
    es: 'Pausar reproducción',
    zh: '暂停播放',
  );
  String get playThisLineLabel => _pick(
    en: 'Play this line',
    es: 'Reproducir esta frase',
    zh: '播放这句话',
  );

  // --- Role Trim ---
  String get cloningVoiceTitle => _pick(
    en: 'Cloning Voice',
    es: 'Clonando voz',
    zh: '克隆声音',
  );
  String get trimVoiceTitle => _pick(
    en: 'Trim Voice',
    es: 'Recortar voz',
    zh: '截取人声',
  );
  String get cancelProcessingAction => _pick(
    en: 'Cancel',
    es: 'Cancelar',
    zh: '取消处理',
  );
  String get trimHeading => _pick(
    en: 'Select a clear speech clip',
    es: 'Elige un fragmento claro de voz',
    zh: '选一段清晰的独白',
  );
  String get trimSubheading => _pick(
    en: 'Select one clear speaker. Up to 4.8 s of the clip is used as reference.',
    es: 'Elige una sola voz clara. Se usan hasta 4,8 s del clip como referencia.',
    zh: '拖动两端，选取清晰的单人独白。最多取其中 4.8 秒作为参考。',
  );
  String get trimStartLabel => _pick(en: 'Start', es: 'Inicio', zh: '起点');
  String get trimEndLabel => _pick(en: 'End', es: 'Fin', zh: '终点');
  String get trimEarlierTooltip => _pick(
    en: 'Earlier 0.1s',
    es: '0,1 s antes',
    zh: '提前 0.1 秒',
  );
  String get trimLaterTooltip => _pick(
    en: 'Later 0.1s',
    es: '0,1 s después',
    zh: '延后 0.1 秒',
  );
  String get trimPrevSegmentTooltip => _pick(
    en: 'Previous segment',
    es: 'Tramo anterior',
    zh: '上一段',
  );
  String get trimNextSegmentTooltip => _pick(
    en: 'Next segment',
    es: 'Tramo siguiente',
    zh: '下一段',
  );
  String trimSelectedDuration(String seconds) => _pick(
    en: 'Selected ${seconds}s',
    es: 'Seleccionado: $seconds s',
    zh: '已选 $seconds 秒',
  );
  String get stopOriginalTooltip => _pick(
    en: 'Stop original',
    es: 'Detener original',
    zh: '停止原声',
  );
  String get playOriginalTooltip => _pick(
    en: 'Play original',
    es: 'Reproducir original',
    zh: '播放原声',
  );
  String get voiceConsentLabel => _pick(
    en: 'This is my voice, or I have permission to use it',
    es: 'Es mi voz o tengo permiso para usarla',
    zh: '这是我的声音，或已获本人授权',
  );
  String get useThisClipAction => _pick(
    en: 'Use this clip',
    es: 'Usar este fragmento',
    zh: '使用这段声音',
  );
  String get trimPlayError => _pick(
    en: 'Playback failed. Please select another clip.',
    es: 'Error de reproducción. Selecciona otro fragmento.',
    zh: '原声播放失败，请重新选择片段',
  );
  String get trimSeekError => _pick(
    en: "Couldn't load this segment. Try another position.",
    es: 'No se pudo cargar este tramo. Prueba otra posición.',
    zh: '无法读取这一段，请换一个位置',
  );
  String get trimEnrollError => _pick(
    en: "Couldn't extract voice. Try a clearer solo speech clip.",
    es: 'No se pudo extraer la voz. Prueba un clip más claro.',
    zh: '未能提取声音，请换一段清晰的独白',
  );

  // --- Platform Bridge Fallbacks ---
  String engineStatusCheckFailed(Object error) => _pick(
    en: 'Engine status check failed: $error',
    es: 'Error al comprobar el motor: $error',
    zh: '引擎状态检查失败：$error',
  );
  String get prosodyStatusUnavailable => _pick(
    en: 'Unable to read prosody director status',
    es: 'No se pudo leer el estado del director de prosodia',
    zh: '无法读取语气导演状态',
  );
  String prosodyStatusReadFailed(Object error) => _pick(
    en: 'Failed to read status: $error',
    es: 'Error al leer el estado: $error',
    zh: '读取状态失败：$error',
  );
  String get prosodyConfigNoResult => _pick(
    en: 'Updating prosody settings returned no result',
    es: 'La actualización de prosodia no devolvió resultado',
    zh: '更新语气导演配置未返回结果',
  );
  String prosodyConfigUpdateFailed(Object error) => _pick(
    en: 'Failed to update settings: $error',
    es: 'Error al actualizar ajustes: $error',
    zh: '更新配置失败：$error',
  );
  String get prosodyImportNoResult => _pick(
    en: 'Import returned no result',
    es: 'La importación no devolvió resultado',
    zh: '导入未返回结果',
  );
  String prosodyImportException(Object error) => _pick(
    en: 'Import failed: $error',
    es: 'Error al importar: $error',
    zh: '导入失败：$error',
  );
  String get prosodyDeleteNoResult => _pick(
    en: 'Delete returned no result',
    es: 'La eliminación no devolvió resultado',
    zh: '删除未返回结果',
  );
  String prosodyDeleteException(Object error) => _pick(
    en: 'Delete failed: $error',
    es: 'Error al eliminar: $error',
    zh: '删除失败：$error',
  );
}
