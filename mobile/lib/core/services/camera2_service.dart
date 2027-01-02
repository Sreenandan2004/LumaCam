import 'dart:async';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// Camera2 Service Bridge
/// Interfaces with Android Camera2 API via MethodChannel 'com.lumacam/camera2'
/// with clean simulator fallback on desktop/tests. Never fabricates reference
/// quality metrics (PSNR/SSIM) when no ground-truth image exists.
class Camera2Service {
  static const MethodChannel _channel = MethodChannel('com.lumacam/camera2');

  int? _textureId;
  int _previewWidth = 1280;
  int _previewHeight = 720;
  int _sensorOrientation = 90;
  bool _isRawSupported = false;
  bool _isInitialized = false;
  String _sensorName = 'Camera2 Bayer RGGB';
  double _currentFps = 0.0;
  double _maxDigitalZoom = 2.0;
  double _zoomRatio = 1.0;
  int _minIso = 50;
  int _maxIso = 3200;
  int _minExposureTimeNs = 1000000; // 1/1000s
  int _maxExposureTimeNs = 250000000; // 1/4s
  String? _bayerPattern;
  double? _rawWhiteLevel;
  bool _onnxLoaded = false;
  String _onnxProvider = 'NONE';

  int? get textureId => _textureId;
  int get previewWidth => _previewWidth;
  int get previewHeight => _previewHeight;
  int get sensorOrientation => _sensorOrientation;
  bool get isRawSupported => _isRawSupported;
  bool get isInitialized => _isInitialized;
  String get sensorName => _sensorName;
  double get currentFps => _currentFps;
  double get maxDigitalZoom => _maxDigitalZoom;
  double get zoomRatio => _zoomRatio;
  int get minIso => _minIso;
  int get maxIso => _maxIso;
  int get minExposureTimeNs => _minExposureTimeNs;
  int get maxExposureTimeNs => _maxExposureTimeNs;
  String? get bayerPattern => _bayerPattern;
  double? get rawWhiteLevel => _rawWhiteLevel;
  bool get onnxLoaded => _onnxLoaded;
  String get onnxProvider => _onnxProvider;

  bool get _isAndroidLive =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.android && _textureId != null;

  /// Initializes Camera2 hardware pipeline on Android, or sets up simulator on non-Android.
  Future<bool> initialize() async {
    if (kIsWeb || defaultTargetPlatform != TargetPlatform.android) {
      _isInitialized = true;
      _textureId = null;
      _isRawSupported = true;
      _sensorName = 'Simulated Camera2 (Desktop/Test)';
      _currentFps = 0.0;
      _maxDigitalZoom = 4.0;
      return true;
    }

    try {
      final Map<dynamic, dynamic>? res = await _channel.invokeMethod('initializeCamera');
      if (res != null) {
        _textureId = res['textureId'] as int?;
        _previewWidth = res['previewWidth'] as int? ?? 1280;
        _previewHeight = res['previewHeight'] as int? ?? 720;
        _sensorOrientation = res['sensorOrientation'] as int? ?? 90;
        _isRawSupported = res['isRawSupported'] as bool? ?? false;
        _sensorName = res['sensorName'] as String? ?? 'Camera2 Standard';
        _currentFps = (res['fps'] as num?)?.toDouble() ?? 0.0;
        _maxDigitalZoom = (res['maxDigitalZoom'] as num?)?.toDouble() ?? 2.0;
        _minIso = res['minIso'] as int? ?? 50;
        _maxIso = res['maxIso'] as int? ?? 3200;
        _minExposureTimeNs = (res['minExposureTimeNs'] as num?)?.toInt() ?? 1000000;
        _maxExposureTimeNs = (res['maxExposureTimeNs'] as num?)?.toInt() ?? 250000000;
        _bayerPattern = res['bayerPattern'] as String?;
        _rawWhiteLevel = (res['rawWhiteLevel'] as num?)?.toDouble();
        _onnxLoaded = res['onnxLoaded'] as bool? ?? false;
        _onnxProvider = res['onnxProvider'] as String? ?? 'NONE';
        _isInitialized = true;
        return true;
      }
    } on PlatformException catch (e) {
      debugPrint('[Camera2Service] PlatformException: ${e.message}');
    } catch (e) {
      debugPrint('[Camera2Service] Initialization error: $e');
    }

    _isInitialized = true;
    _textureId = null;
    _isRawSupported = false;
    _sensorName = 'Camera Unavailable';
    _currentFps = 0.0;
    return false;
  }

  /// Sends exposure factor alpha to the native Camera2 pipeline.
  Future<void> setExposureAlpha(double alpha) async {
    if (_isAndroidLive) {
      try {
        await _channel.invokeMethod('setExposureAlpha', {'alpha': alpha});
      } catch (e) {
        debugPrint('[Camera2Service] setExposureAlpha error: $e');
      }
    }
  }

  /// Sets digital zoom ratio via SCALER_CROP_REGION on preview and captures.
  Future<double> setZoom(double zoomRatio) async {
    final clamped = zoomRatio.clamp(1.0, _maxDigitalZoom);
    _zoomRatio = clamped;
    if (_isAndroidLive) {
      try {
        final double? applied = await _channel.invokeMethod('setZoom', {'zoomRatio': clamped});
        if (applied != null) _zoomRatio = applied;
      } catch (e) {
        debugPrint('[Camera2Service] setZoom error: $e');
      }
    }
    return _zoomRatio;
  }

  /// Triggers tap-to-focus and AE metering at normalized viewfinder coords (0..1, 0..1).
  Future<bool> setFocusPoint(double normX, double normY, {int quarterTurns = 0}) async {
    if (!_isAndroidLive) return true;
    try {
      final bool? ok = await _channel.invokeMethod('setFocusPoint', {
        'x': normX.clamp(0.0, 1.0),
        'y': normY.clamp(0.0, 1.0),
        'quarterTurns': quarterTurns,
      });
      return ok ?? false;
    } catch (e) {
      debugPrint('[Camera2Service] setFocusPoint error: $e');
      return false;
    }
  }

  /// Switches between hardware Auto-Exposure and manual ISO/shutter speed (PRO mode).
  Future<bool> setManualExposure({
    required bool manual,
    int? iso,
    int? exposureTimeNs,
  }) async {
    if (!_isAndroidLive) return true;
    try {
      await _channel.invokeMethod('setManualExposure', {
        'manual': manual,
        'iso': iso,
        'exposureTimeNs': exposureTimeNs,
      });
      return true;
    } catch (e) {
      debugPrint('[Camera2Service] setManualExposure error: $e');
      return false;
    }
  }

  /// Fetches live measured hardware telemetry from Camera2.
  Future<Map<String, dynamic>?> getTelemetry() async {
    if (!_isAndroidLive) return null;
    try {
      final Map<dynamic, dynamic>? res = await _channel.invokeMethod('getTelemetry');
      if (res == null) return null;
      _currentFps = (res['fps'] as num?)?.toDouble() ?? _currentFps;
      _zoomRatio = (res['zoomRatio'] as num?)?.toDouble() ?? _zoomRatio;
      _bayerPattern = res['bayerPattern'] as String? ?? _bayerPattern;
      _rawWhiteLevel = (res['rawWhiteLevel'] as num?)?.toDouble() ?? _rawWhiteLevel;
      _onnxLoaded = res['onnxLoaded'] as bool? ?? _onnxLoaded;
      _onnxProvider = res['onnxProvider'] as String? ?? _onnxProvider;
      return {
        'fps': _currentFps,
        'iso': res['iso'] as int?,
        'exposureTimeNs': (res['exposureTimeNs'] as num?)?.toInt(),
        'meanLuma': (res['meanLuma'] as num?)?.toDouble(),
        'zoomRatio': _zoomRatio,
        'lastCaptureLatencyMs': (res['lastCaptureLatencyMs'] as num?)?.toDouble(),
        'isManualExposure': res['isManualExposure'] as bool? ?? false,
        'isRawSupported': res['isRawSupported'] as bool? ?? _isRawSupported,
        'bayerPattern': _bayerPattern,
        'rawWhiteLevel': _rawWhiteLevel,
        'onnxLoaded': _onnxLoaded,
        'onnxProvider': _onnxProvider,
      };
    } catch (e) {
      debugPrint('[Camera2Service] getTelemetry error: $e');
      return null;
    }
  }

  /// Queries on-device ONNX Runtime load state and Camera2 RAW_SENSOR calibration metadata.
  Future<Map<String, dynamic>?> getOnnxStatus() async {
    if (kIsWeb || defaultTargetPlatform != TargetPlatform.android) return null;
    try {
      final Map<dynamic, dynamic>? res = await _channel.invokeMethod('getOnnxStatus');
      if (res == null) return null;
      _onnxLoaded = res['loaded'] as bool? ?? false;
      _onnxProvider = res['provider'] as String? ?? 'NONE';
      _bayerPattern = res['bayerPattern'] as String? ?? _bayerPattern;
      _rawWhiteLevel = (res['rawWhiteLevel'] as num?)?.toDouble() ?? _rawWhiteLevel;
      return Map<String, dynamic>.from(res);
    } catch (e) {
      debugPrint('[Camera2Service] getOnnxStatus error: $e');
      return null;
    }
  }

  /// Retries loading the staged ONNX generator model on Android.
  Future<Map<String, dynamic>?> loadOnnxModel({bool preferNnapi = true}) async {
    if (kIsWeb || defaultTargetPlatform != TargetPlatform.android) return null;
    try {
      final Map<dynamic, dynamic>? res = await _channel.invokeMethod(
        'loadOnnxModel',
        {'preferNnapi': preferNnapi},
      );
      if (res == null) return null;
      _onnxLoaded = res['loaded'] as bool? ?? false;
      _onnxProvider = res['provider'] as String? ?? 'NONE';
      return Map<String, dynamic>.from(res);
    } catch (e) {
      debugPrint('[Camera2Service] loadOnnxModel error: $e');
      return null;
    }
  }

  /// Captures a sensor frame burst and returns real measured telemetry payload.
  Future<Map<String, dynamic>> captureImage({
    required double alpha,
    int quarterTurns = 0,
    String mode = 'NIGHT SIGHT',
    bool applyIsp = true,
  }) async {
    if (_isAndroidLive) {
      try {
        final Map<dynamic, dynamic>? res = await _channel.invokeMethod('captureImage', {
          'alpha': alpha,
          'quarterTurns': quarterTurns,
          'mode': mode,
          'applyIsp': applyIsp,
        });
        if (res != null) {
          return {
            'imageBytes': res['imageBytes'] as Uint8List?,
            'beforeBytes': res['beforeBytes'] as Uint8List?,
            'width': res['width'] as int? ?? _previewWidth,
            'height': res['height'] as int? ?? _previewHeight,
            'alpha': (res['alpha'] as num?)?.toDouble() ?? alpha,
            'latencyMs': (res['latencyMs'] as num?)?.toDouble(),
            'psnr': (res['psnr'] as num?)?.toDouble(),
            'ssim': (res['ssim'] as num?)?.toDouble(),
            'framesIntegrated': res['framesIntegrated'] as int? ?? 0,
            'meanLuma': (res['meanLuma'] as num?)?.toDouble(),
            'sharpnessScore': (res['sharpnessScore'] as num?)?.toInt(),
            'zoomRatio': (res['zoomRatio'] as num?)?.toDouble() ?? _zoomRatio,
            'iso': res['iso'] as int?,
            'exposureTimeNs': (res['exposureTimeNs'] as num?)?.toInt(),
            'isRaw': res['isRaw'] as bool? ?? _isRawSupported,
            'sensorOrientation': res['sensorOrientation'] as int? ?? _sensorOrientation,
            'ispApplied': res['ispApplied'] as bool? ?? applyIsp,
            'pipeline': res['pipeline'] as String?,
            'modelLatencyMs': (res['modelLatencyMs'] as num?)?.toDouble(),
            'error': res['error'] as String?,
          };
        }
      } catch (e) {
        debugPrint('[Camera2Service] Native capture error: $e');
      }
    }

    // Simulator payload for desktop/tests: no fabricated PSNR/SSIM/latency numbers.
    await Future.delayed(const Duration(milliseconds: 250));
    return {
      'imageBytes': null,
      'beforeBytes': null,
      'width': _previewWidth,
      'height': _previewHeight,
      'alpha': alpha,
      'latencyMs': null,
      'psnr': null,
      'ssim': null,
      'framesIntegrated': 0,
      'meanLuma': null,
      'sharpnessScore': null,
      'zoomRatio': _zoomRatio,
      'iso': null,
      'exposureTimeNs': null,
      'isRaw': _isRawSupported,
      'sensorOrientation': _sensorOrientation,
      'ispApplied': applyIsp,
    };
  }

  /// Saves image bytes to Android MediaStore in Pictures/LumaCam.
  Future<String?> saveImageToGallery(Uint8List imageBytes, {String? title}) async {
    if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) {
      try {
        final String? uri = await _channel.invokeMethod('saveImageToGallery', {
          'imageBytes': imageBytes,
          'title': title ?? 'LumaCam_${DateTime.now().millisecondsSinceEpoch}',
        });
        return uri;
      } catch (e) {
        debugPrint('[Camera2Service] saveImageToGallery error: $e');
      }
    }
    return null;
  }

  /// Opens a saved MediaStore photo URI (or the gallery) on Android.
  Future<bool> openGallery({String? uri}) async {
    if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) {
      try {
        final bool? ok = await _channel.invokeMethod('openGallery', {'uri': uri});
        return ok ?? false;
      } catch (e) {
        debugPrint('[Camera2Service] openGallery error: $e');
      }
    }
    return false;
  }

  /// Disposes camera session and releases hardware surfaces.
  Future<void> dispose() async {
    if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) {
      try {
        await _channel.invokeMethod('dispose');
      } catch (e) {
        debugPrint('[Camera2Service] dispose error: $e');
      }
    }
    _isInitialized = false;
    _textureId = null;
  }
}
