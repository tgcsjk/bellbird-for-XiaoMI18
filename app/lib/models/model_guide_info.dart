/// Chipset support classification returned by Android `DeviceModelGuide`.
enum ChipSupportState {
  supported('supported'),
  unsupported('unsupported'),
  needsAdaptation('needs_adaptation');

  const ChipSupportState(this.wireValue);

  final String wireValue;

  static ChipSupportState? tryParse(String? raw) => switch (raw?.trim()) {
    'supported' => ChipSupportState.supported,
    'unsupported' => ChipSupportState.unsupported,
    'needs_adaptation' => ChipSupportState.needsAdaptation,
    _ => null,
  };
}

/// Read-only device SoC identification and Model Pack setup recommendation
/// returned by the Android shell over `MethodChannel('io.bellbird.tts/tts')`.
class DeviceModelGuideInfo {
  const DeviceModelGuideInfo({
    this.socModel = '',
    this.hardware = '',
    this.board = '',
    this.displaySocCode = '',
    this.chipNameZh = '',
    this.chipNameEn = '',
    this.vendor = '',
    this.targetTag = 'unknown',
    this.hexagonArch = '',
    this.supportTier = 'unknown',
    ChipSupportState? chipSupportState,
    this.unsupportedReason = '',
    this.recommendedPackFilename = '',
    this.downloadUrl = defaultDownloadUrl,
    this.installedPackCount = 0,
    this.engineReady = false,
    this.appVersionCode = 0,
  }) : _explicitSupportState = chipSupportState;

  static const String defaultDownloadUrl =
      'https://keanji-x.github.io/bellbird/download.html?chip=other';
  static const String detectApkFilename = 'Bellbird-Detect.apk';
  static const String deviceReportIssueUrl =
      'https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml';
  static const String detectApkReleaseUrl =
      'https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0';

  final String socModel;
  final String hardware;
  final String board;
  final String displaySocCode;
  final String chipNameZh;
  final String chipNameEn;
  final String vendor;
  final String targetTag;
  final String hexagonArch;
  final String supportTier;
  final ChipSupportState? _explicitSupportState;
  final String unsupportedReason;
  final String recommendedPackFilename;
  final String downloadUrl;
  final int installedPackCount;
  final bool engineReady;
  final int appVersionCode;

  static const Set<String> _w4a16Arches = {'v73', 'v75', 'v79', 'v81', 'v85'};

  /// Effective chipset support classification, falling back to derivation from
  /// `vendor` / `hexagonArch` / `targetTag` / `supportTier` when omitted.
  ChipSupportState get chipSupportState =>
      _explicitSupportState ??
      _deriveChipSupportState(
        vendor: vendor,
        hexagonArch: hexagonArch,
        targetTag: targetTag,
        supportTier: supportTier,
        unsupportedReason: unsupportedReason,
      );

  static ChipSupportState _deriveChipSupportState({
    required String vendor,
    required String hexagonArch,
    required String targetTag,
    required String supportTier,
    required String unsupportedReason,
  }) {
    final cleanVendor = vendor.trim().toLowerCase();
    final cleanArch = hexagonArch.trim().toLowerCase();
    final cleanTier = supportTier.trim().toLowerCase();
    final cleanTag = targetTag.trim().toLowerCase();
    if (unsupportedReason.trim().isNotEmpty || cleanTier == 'unsupported') {
      return ChipSupportState.unsupported;
    }
    if (cleanVendor.isNotEmpty && cleanVendor != 'qualcomm') {
      return ChipSupportState.unsupported;
    }
    if (cleanArch == 'v69' || cleanTag == 'qnn:v69') {
      return ChipSupportState.unsupported;
    }
    final isW4a16 =
        _w4a16Arches.contains(cleanArch) ||
        _w4a16Arches.any((arch) => cleanTag == 'qnn:$arch');
    if (isW4a16 && (cleanTier == 'verified' || cleanTier == 'compat')) {
      return ChipSupportState.supported;
    }
    return ChipSupportState.needsAdaptation;
  }

  /// True when this device maps to a verified or compat W4A16 NPU target.
  bool get isNpuPackRecommended =>
      chipSupportState == ChipSupportState.supported;

  /// True when the SoC was matched to a known marketing name.
  bool get isChipRecognized =>
      chipNameZh.trim().isNotEmpty || chipNameEn.trim().isNotEmpty;

  /// Friendly bilingual chip summary, e.g. `骁龙 8 至尊版 (SM8750 · v79)` or
  /// `Snapdragon 8 Gen 3 (SM8650Q · v75)`.
  String localizedChipLabel({
    required bool isZh,
    required String unknownLabel,
  }) {
    final name = (isZh ? chipNameZh : chipNameEn).trim();
    final code = displaySocCode.trim();
    final arch = hexagonArch.trim();
    if (name.isNotEmpty) {
      final details = [
        if (code.isNotEmpty) code,
        if (arch.isNotEmpty) arch,
      ].join(' · ');
      return details.isEmpty ? name : '$name ($details)';
    }
    return code.isEmpty ? unknownLabel : '$unknownLabel ($code)';
  }

  static final RegExp _controlAndNewlineRe = RegExp(r'[\x00-\x1F\x7F]+');
  static final RegExp _safeHardwarePropRe = RegExp(r'^[A-Za-z0-9._:+/ -]{1,48}$');
  static final RegExp _macAddressLikeRe = RegExp(
    r'(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}',
  );
  static final RegExp _longDigitOrHexIdRe = RegExp(
    r'[0-9]{10,}|[0-9A-Fa-f]{12,}',
  );
  static final RegExp _multiSpaceRe = RegExp(r'\s+');

  /// Sanitizes an arbitrary ROM hardware property before display or clipboard
  /// copy so malformed, multiline, or identifier-like strings (IMEI / MAC /
  /// serial / Android ID) can never leak verbatim.
  static String sanitizeHardwareProp(String raw) {
    final normalized = raw
        .replaceAll(_controlAndNewlineRe, ' ')
        .replaceAll(_multiSpaceRe, ' ')
        .trim();
    if (normalized.isEmpty) return 'unknown';
    if (!_safeHardwarePropRe.hasMatch(normalized)) return 'redacted';
    if (_macAddressLikeRe.hasMatch(normalized) ||
        _longDigitOrHexIdRe.hasMatch(normalized)) {
      return 'redacted';
    }
    return normalized;
  }

  /// Strictly non-sensitive hardware summary safe to display and copy into a
  /// GitHub device report. Never contains IMEI, Android ID, serialno, or MAC.
  String sanitizedHardwareSummary({bool isZh = false}) {
    final lines = <String>[];
    if (isChipRecognized) {
      final label = localizedChipLabel(isZh: isZh, unknownLabel: 'unknown');
      if (label.isNotEmpty) lines.add('chip: $label');
    }
    lines.add('soc_model: ${sanitizeHardwareProp(socModel)}');
    lines.add('hardware: ${sanitizeHardwareProp(hardware)}');
    lines.add('board: ${sanitizeHardwareProp(board)}');
    lines.add('target_tag: ${sanitizeHardwareProp(targetTag)}');
    lines.add('support_tier: ${sanitizeHardwareProp(supportTier)}');
    return lines.join('\n');
  }

  factory DeviceModelGuideInfo.fallback() => const DeviceModelGuideInfo();

  factory DeviceModelGuideInfo.fromMap(Map<dynamic, dynamic> map) {
    final url = (map['downloadUrl'] as String?)?.trim() ?? '';
    final pack = (map['recommendedPackFilename'] as String?)?.trim() ?? '';
    final tag = (map['targetTag'] as String?)?.trim() ?? '';
    final tier = (map['supportTier'] as String?)?.trim() ?? '';
    final vendor = (map['vendor'] as String?)?.trim() ?? '';
    final reason = (map['unsupportedReason'] as String?)?.trim() ?? '';
    final parsedState = ChipSupportState.tryParse(
      map['chipSupportState'] as String?,
    );
    return DeviceModelGuideInfo(
      socModel: (map['socModel'] as String?) ?? '',
      hardware: (map['hardware'] as String?) ?? '',
      board: (map['board'] as String?) ?? '',
      displaySocCode: (map['displaySocCode'] as String?) ?? '',
      chipNameZh: (map['chipNameZh'] as String?) ?? '',
      chipNameEn: (map['chipNameEn'] as String?) ?? '',
      vendor: vendor,
      targetTag: tag.isEmpty ? 'unknown' : tag,
      hexagonArch: (map['hexagonArch'] as String?) ?? '',
      supportTier: tier.isEmpty ? 'unknown' : tier,
      chipSupportState: parsedState,
      unsupportedReason: reason,
      recommendedPackFilename: pack,
      downloadUrl: url.isEmpty ? defaultDownloadUrl : url,
      installedPackCount: (map['installedPackCount'] as num?)?.toInt() ?? 0,
      engineReady: map['engineReady'] == true,
      appVersionCode: switch (map['appVersionCode']) {
        final int v when v >= 0 => v,
        _ => 0,
      },
    );
  }
}
