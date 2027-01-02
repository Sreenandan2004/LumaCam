import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter/material.dart';
import '../../core/constants/gcam_colors.dart';
import '../../core/models/benchmark_metrics.dart';
import '../../core/services/camera2_service.dart';
import '../widgets/before_after_slider.dart';
import '../widgets/gcam_exposure_slider.dart';
import '../widgets/gcam_mode_carousel.dart';
import '../widgets/gcam_shutter_button.dart';
import '../widgets/gcam_top_bar.dart';
import '../widgets/metrics_hud_overlay.dart';
import '../widgets/training_insights_sheet.dart';
import 'captured_preview_screen.dart';

/// Main Google Pixel GCam Interface Screen.
/// Wires Camera2 live preview, SCALER_CROP_REGION zoom (1x/2x), tap-to-focus/AE reticle,
/// PRO manual ISO/shutter controls, real measured telemetry, and saved gallery navigation.
class GCamCameraScreen extends StatefulWidget {
  const GCamCameraScreen({super.key});

  @override
  State<GCamCameraScreen> createState() => _GCamCameraScreenState();
}

class _GCamCameraScreenState extends State<GCamCameraScreen> with SingleTickerProviderStateMixin {
  final Camera2Service _camera2Service = Camera2Service();
  late AnimationController _captureAnimationController;

  Timer? _telemetryTimer;
  Timer? _focusReticleTimer;

  // Camera & UI State
  double _exposureAlpha = 100.0;
  double _selectedZoom = 1.0;
  bool _isHudVisible = true;
  bool _isCapturing = false;
  double _captureProgress = 0.0;
  int _selectedModeIndex = 1; // Default: 'NIGHT SIGHT'
  bool _useIspPipeline = true;
  int _comparisonSampleIndex = 0;
  bool _showShutterFlash = false;
  bool _isSafeDemoMode = false;
  int _viewfinderQuarterTurns = 0;

  // Tap-to-focus reticle state
  Offset? _focusPoint;

  // PRO manual exposure state
  bool _isManualExposure = false;
  int _manualIso = 400;
  int _manualExposureTimeNs = 16666667; // 1/60s

  // Real live telemetry
  double _liveFps = 0.0;
  int? _liveIso;
  int? _liveExposureTimeNs;
  double? _liveMeanLuma;
  double? _lastCaptureLatencyMs;

  // Latest captured photo for gallery thumbnail navigation
  Uint8List? _lastCapturedBytes;
  Uint8List? _lastBeforeBytes;
  String? _lastSavedUri;
  Map<String, dynamic>? _lastCaptureMeta;

  final List<String> _cameraModes = [
    'BURST',
    'NIGHT SIGHT',
    'PRO',
  ];

  final List<Map<String, String>> _samplePairs = [
    {
      'before': 'assets/samples/dark_raw.png',
      'after': 'assets/samples/lumacam_isp.png',
      'beforeLabel': 'RAW BAYER (DARK)',
      'afterLabel': 'LUMACAM + GCAM ISP',
    },
    {
      'before': 'assets/samples/linear_iso.png',
      'after': 'assets/samples/lumacam_enhanced.png',
      'beforeLabel': 'LINEAR ISO BOOST',
      'afterLabel': 'ATTN U-NET GAN',
    },
    {
      'before': 'assets/samples/lumacam_enhanced.png',
      'after': 'assets/samples/lumacam_isp.png',
      'beforeLabel': 'RAW GAN (NO ISP)',
      'afterLabel': 'GAN + COLOR SCIENCE',
    },
  ];

  @override
  void initState() {
    super.initState();
    _captureAnimationController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1500),
    )..addListener(() {
        if (mounted) {
          setState(() => _captureProgress = _captureAnimationController.value);
        }
      });
    _initCamera();
  }

  Future<void> _initCamera() async {
    await _camera2Service.initialize();
    if (!mounted) return;
    setState(() {
      _manualIso = _manualIso.clamp(_camera2Service.minIso, _camera2Service.maxIso);
      _manualExposureTimeNs = _manualExposureTimeNs.clamp(
        _camera2Service.minExposureTimeNs,
        _camera2Service.maxExposureTimeNs,
      );
      _liveFps = _camera2Service.currentFps;
    });
    _startTelemetryPolling();
  }

  void _startTelemetryPolling() {
    _telemetryTimer?.cancel();
    if (_camera2Service.textureId == null) return;
    _telemetryTimer = Timer.periodic(const Duration(seconds: 1), (_) async {
      final data = await _camera2Service.getTelemetry();
      if (!mounted || data == null) return;
      setState(() {
        _liveFps = (data['fps'] as num?)?.toDouble() ?? _liveFps;
        _liveIso = data['iso'] as int?;
        _liveExposureTimeNs = data['exposureTimeNs'] as int?;
        _liveMeanLuma = (data['meanLuma'] as num?)?.toDouble();
        _lastCaptureLatencyMs = (data['lastCaptureLatencyMs'] as num?)?.toDouble();
      });
    });
  }

  @override
  void dispose() {
    _telemetryTimer?.cancel();
    _focusReticleTimer?.cancel();
    _captureAnimationController.dispose();
    _camera2Service.dispose();
    super.dispose();
  }

  String _formatShutter(int ns) {
    final sec = ns / 1e9;
    if (sec >= 0.5) return '${sec.toStringAsFixed(1)}s';
    return '1/${(1.0 / sec).round()}s';
  }

  double _exposureToSlider(int ns) {
    final minLog = math.log(_camera2Service.minExposureTimeNs.toDouble());
    final maxLog = math.log(_camera2Service.maxExposureTimeNs.toDouble());
    if (maxLog <= minLog) return 0.5;
    return ((math.log(ns.toDouble()) - minLog) / (maxLog - minLog)).clamp(0.0, 1.0);
  }

  int _sliderToExposure(double val) {
    final minLog = math.log(_camera2Service.minExposureTimeNs.toDouble());
    final maxLog = math.log(_camera2Service.maxExposureTimeNs.toDouble());
    return math.exp(minLog + val.clamp(0.0, 1.0) * (maxLog - minLog)).round();
  }

  void _handleZoomChange(double zoom) async {
    final applied = await _camera2Service.setZoom(zoom);
    if (mounted) {
      setState(() => _selectedZoom = applied);
    }
  }

  void _handleViewfinderTap(TapUpDetails details, BoxConstraints constraints) {
    if (_isCapturing || _isSafeDemoMode) return;
    final normX = (details.localPosition.dx / constraints.maxWidth).clamp(0.0, 1.0);
    final normY = (details.localPosition.dy / constraints.maxHeight).clamp(0.0, 1.0);

    setState(() => _focusPoint = details.localPosition);
    _camera2Service.setFocusPoint(normX, normY, quarterTurns: _viewfinderQuarterTurns);

    _focusReticleTimer?.cancel();
    _focusReticleTimer = Timer(const Duration(milliseconds: 1800), () {
      if (mounted) setState(() => _focusPoint = null);
    });
  }

  void _applyManualExposure({bool? manual, int? iso, int? exposureTimeNs}) {
    final nextManual = manual ?? _isManualExposure;
    final nextIso = (iso ?? _manualIso).clamp(_camera2Service.minIso, _camera2Service.maxIso);
    final nextExp = (exposureTimeNs ?? _manualExposureTimeNs)
        .clamp(_camera2Service.minExposureTimeNs, _camera2Service.maxExposureTimeNs);

    setState(() {
      _isManualExposure = nextManual;
      _manualIso = nextIso;
      _manualExposureTimeNs = nextExp;
    });

    _camera2Service.setManualExposure(
      manual: nextManual,
      iso: nextIso,
      exposureTimeNs: nextExp,
    );
  }

  void _handleGalleryTap() async {
    if (_isSafeDemoMode) {
      setState(() {
        _comparisonSampleIndex = (_comparisonSampleIndex + 1) % _samplePairs.length;
      });
      return;
    }

    if (_lastSavedUri != null) {
      final opened = await _camera2Service.openGallery(uri: _lastSavedUri);
      if (opened) return;
    }

    if (_lastCapturedBytes != null) {
      if (!mounted) return;
      final meta = _lastCaptureMeta ?? {};
      Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => CapturedPreviewScreen(
            imageBytes: _lastCapturedBytes,
            beforeBytes: _lastBeforeBytes,
            initialAlpha: (meta['alpha'] as num?)?.toDouble() ?? _exposureAlpha,
            latencyMs: (meta['latencyMs'] as num?)?.toDouble(),
            psnr: (meta['psnr'] as num?)?.toDouble(),
            ssim: (meta['ssim'] as num?)?.toDouble(),
            framesIntegrated: meta['framesIntegrated'] as int? ?? 0,
            meanLuma: (meta['meanLuma'] as num?)?.toDouble(),
            zoomRatio: (meta['zoomRatio'] as num?)?.toDouble() ?? _selectedZoom,
            iso: meta['iso'] as int?,
            exposureTimeNs: meta['exposureTimeNs'] as int?,
            isRaw: meta['isRaw'] as bool? ?? _camera2Service.isRawSupported,
            ispApplied: meta['ispApplied'] as bool? ?? _useIspPipeline,
            onPhotoSaved: (uri) {
              if (mounted) setState(() => _lastSavedUri = uri);
            },
          ),
        ),
      );
      return;
    }

    final openedGallery = await _camera2Service.openGallery();
    if (!openedGallery && mounted) {
      setState(() {
        _comparisonSampleIndex = (_comparisonSampleIndex + 1) % _samplePairs.length;
      });
    }
  }

  void _handleShutterPress() async {
    if (_isCapturing) return;

    final activeMode = _cameraModes[_selectedModeIndex];
    final animDuration = activeMode == 'BURST'
        ? const Duration(milliseconds: 250)
        : (activeMode == 'PRO' ? const Duration(milliseconds: 500) : const Duration(milliseconds: 1500));

    _captureAnimationController.duration = animDuration;

    setState(() {
      _isCapturing = true;
      _captureProgress = 0.0;
    });

    final animFuture = _captureAnimationController.forward(from: 0.0);
    final captureFuture = _camera2Service.captureImage(
      alpha: _exposureAlpha,
      quarterTurns: _viewfinderQuarterTurns,
      mode: activeMode,
      applyIsp: _useIspPipeline,
    );

    final results = await Future.wait<dynamic>([
      captureFuture,
      animFuture,
    ]);

    if (mounted) {
      setState(() {
        _captureProgress = 1.0;
        _showShutterFlash = true;
      });

      await Future.delayed(const Duration(milliseconds: 80));
      if (mounted) {
        final result = results[0] as Map<String, dynamic>;
        final capturedBytes = result['imageBytes'] as Uint8List?;
        final beforeBytes = result['beforeBytes'] as Uint8List?;
        final error = result['error'] as String?;

        setState(() {
          _showShutterFlash = false;
          _isCapturing = false;
          _comparisonSampleIndex = (_comparisonSampleIndex + 1) % _samplePairs.length;
          _lastCaptureLatencyMs = (result['latencyMs'] as num?)?.toDouble() ?? _lastCaptureLatencyMs;
          if (capturedBytes != null) {
            _lastCapturedBytes = capturedBytes;
            _lastBeforeBytes = beforeBytes;
            _lastCaptureMeta = result;
            _lastSavedUri = null;
          }
        });

        // A failed capture must not open the preview, which would show a bundled sample photo instead
        if (error != null) {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(backgroundColor: Colors.redAccent, content: Text('Capture failed: $error')),
          );
          return;
        }

        Navigator.push(
          context,
          MaterialPageRoute(
            builder: (_) => CapturedPreviewScreen(
              pipeline: result['pipeline'] as String?,
              imageBytes: capturedBytes,
              beforeBytes: beforeBytes,
              initialAlpha: _exposureAlpha,
              latencyMs: (result['latencyMs'] as num?)?.toDouble(),
              psnr: (result['psnr'] as num?)?.toDouble(),
              ssim: (result['ssim'] as num?)?.toDouble(),
              framesIntegrated: result['framesIntegrated'] as int? ?? 0,
              meanLuma: (result['meanLuma'] as num?)?.toDouble(),
              zoomRatio: (result['zoomRatio'] as num?)?.toDouble() ?? _selectedZoom,
              iso: result['iso'] as int?,
              exposureTimeNs: result['exposureTimeNs'] as int?,
              isRaw: result['isRaw'] as bool? ?? _camera2Service.isRawSupported,
              ispApplied: result['ispApplied'] as bool? ?? _useIspPipeline,
              onPhotoSaved: (uri) {
                if (mounted) setState(() => _lastSavedUri = uri);
              },
            ),
          ),
        );
      }
    }
  }

  void _rotateViewfinderOrientation() {
    setState(() {
      _viewfinderQuarterTurns = (_viewfinderQuarterTurns + 1) % 4;
    });
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        backgroundColor: GCamColors.surfaceElevated,
        content: Text(
          'Viewfinder Orientation: ${_viewfinderQuarterTurns * 90}°',
          style: const TextStyle(fontSize: 12),
        ),
        duration: const Duration(seconds: 1),
      ),
    );
  }

  void _openTrainingInsights() {
    showModalBottomSheet(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      builder: (_) => const TrainingInsightsSheet(),
    );
  }

  @override
  Widget build(BuildContext context) {
    final currentPair = _samplePairs[_comparisonSampleIndex];
    final isLive = !_isSafeDemoMode && _camera2Service.textureId != null;
    final isProMode = _cameraModes[_selectedModeIndex] == 'PRO';

    final currentMetrics = BenchmarkMetrics(
      exposureAlpha: _exposureAlpha,
      latencyMs: _lastCaptureLatencyMs,
      fps: isLive ? _liveFps : 0.0,
      meanLuma: _liveMeanLuma,
      iso: _isManualExposure ? _manualIso : _liveIso,
      exposureTimeNs: _isManualExposure ? _manualExposureTimeNs : _liveExposureTimeNs,
      zoomRatio: _selectedZoom,
      activeDevice: _camera2Service.sensorName,
      pipelineLabel: _camera2Service.onnxLoaded
          ? 'ORT ${_camera2Service.onnxProvider} • INT8'
          : 'ISP Burst (ONNX unstaged)',
      ispStage: _useIspPipeline
          ? 'Lucky Imaging + Chroma Clean + Edge Pop'
          : 'Bypassed (Raw Anchor Decode)',
      isLiveHardware: isLive,
    );

    return Scaffold(
      backgroundColor: GCamColors.background,
      body: SafeArea(
        child: Column(
          children: [
            // 1. Top GCam Bar
            GCamTopBar(
              isHudVisible: _isHudVisible,
              onToggleHud: () => setState(() => _isHudVisible = !_isHudVisible),
              onOpenTrainingInsights: _openTrainingInsights,
              isSafeDemoMode: _isSafeDemoMode,
              onRotateOrientation: _rotateViewfinderOrientation,
              onToggleSafeDemo: () {
                setState(() => _isSafeDemoMode = !_isSafeDemoMode);
                ScaffoldMessenger.of(context).showSnackBar(
                  SnackBar(
                    backgroundColor: GCamColors.surfaceElevated,
                    content: Text(
                      _isSafeDemoMode
                          ? 'Safe Demo Mode: Showing Sample Comparison Pairs'
                          : 'Live Camera Mode Active',
                      style: const TextStyle(fontSize: 12),
                    ),
                    duration: const Duration(seconds: 2),
                  ),
                );
              },
            ),

            // 2. Main Viewfinder
            Expanded(
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(24),
                  child: Container(
                    color: Colors.black,
                    child: LayoutBuilder(
                      builder: (context, constraints) {
                        return Stack(
                          children: [
                            // Hardware Viewfinder Stream or Split Comparison
                            Positioned.fill(
                              child: isLive
                                  ? GestureDetector(
                                      behavior: HitTestBehavior.opaque,
                                      onTapUp: (d) => _handleViewfinderTap(d, constraints),
                                      child: ClipRect(
                                        child: FittedBox(
                                          fit: BoxFit.cover,
                                          child: SizedBox(
                                            width: (_viewfinderQuarterTurns % 2 != 0)
                                                ? _camera2Service.previewHeight.toDouble()
                                                : _camera2Service.previewWidth.toDouble(),
                                            height: (_viewfinderQuarterTurns % 2 != 0)
                                                ? _camera2Service.previewWidth.toDouble()
                                                : _camera2Service.previewHeight.toDouble(),
                                            child: RotatedBox(
                                              quarterTurns: _viewfinderQuarterTurns,
                                              child: Texture(textureId: _camera2Service.textureId!),
                                            ),
                                          ),
                                        ),
                                      ),
                                    )
                                  : (_isSafeDemoMode
                                      ? BeforeAfterSlider(
                                          key: ValueKey('sample_$_comparisonSampleIndex'),
                                          beforeImagePath: currentPair['before']!,
                                          afterImagePath: currentPair['after']!,
                                          beforeLabel: currentPair['beforeLabel']!,
                                          afterLabel: currentPair['afterLabel']!,
                                        )
                                      : GestureDetector(
                                          onTapUp: (d) {
                                            _handleViewfinderTap(d, constraints);
                                            _initCamera();
                                          },
                                          child: Container(
                                            color: Colors.black,
                                            child: const Center(
                                              child: Column(
                                                mainAxisSize: MainAxisSize.min,
                                                children: [
                                                  Icon(Icons.videocam_rounded, color: GCamColors.accentGreen, size: 44),
                                                  SizedBox(height: 12),
                                                  Text(
                                                    'Connecting Camera2 Sensor...',
                                                    style: TextStyle(
                                                      color: GCamColors.textPrimary,
                                                      fontSize: 13,
                                                      fontWeight: FontWeight.bold,
                                                    ),
                                                  ),
                                                  SizedBox(height: 6),
                                                  Text(
                                                    'Tap to grant Camera permission or retry',
                                                    style: TextStyle(color: GCamColors.textSecondary, fontSize: 11),
                                                  ),
                                                ],
                                              ),
                                            ),
                                          ),
                                        )),
                            ),

                            // Tap-to-Focus / AE Reticle
                            if (_focusPoint != null && !_isCapturing)
                              Positioned(
                                left: _focusPoint!.dx - 32,
                                top: _focusPoint!.dy - 32,
                                child: IgnorePointer(
                                  child: Container(
                                    width: 64,
                                    height: 64,
                                    decoration: BoxDecoration(
                                      shape: BoxShape.circle,
                                      border: Border.all(
                                        color: GCamColors.accentAmber,
                                        width: 2.0,
                                      ),
                                    ),
                                    child: const Center(
                                      child: Icon(
                                        Icons.wb_sunny_outlined,
                                        color: GCamColors.accentAmber,
                                        size: 16,
                                      ),
                                    ),
                                  ),
                                ),
                              ),

                            // Night Sight / Burst Progress Overlay
                            if (_isCapturing)
                              Positioned.fill(
                                child: Container(
                                  color: Colors.black.withValues(alpha: 0.65),
                                  child: Center(
                                    child: Column(
                                      mainAxisSize: MainAxisSize.min,
                                      children: [
                                        SizedBox(
                                          width: 72,
                                          height: 72,
                                          child: Stack(
                                            fit: StackFit.expand,
                                            children: [
                                              CircularProgressIndicator(
                                                value: _captureProgress < 1.0 ? _captureProgress : null,
                                                strokeWidth: 4.5,
                                                valueColor: const AlwaysStoppedAnimation<Color>(GCamColors.accentAmber),
                                                backgroundColor: Colors.white24,
                                              ),
                                              Center(
                                                child: Text(
                                                  _cameraModes[_selectedModeIndex] == 'BURST'
                                                      ? 'BURST'
                                                      : '${((1.0 - _captureProgress) * 1.5).clamp(0.0, 1.5).toStringAsFixed(1)}s',
                                                  style: TextStyle(
                                                    color: Colors.white,
                                                    fontWeight: FontWeight.bold,
                                                    fontSize: _cameraModes[_selectedModeIndex] == 'BURST' ? 10 : 13,
                                                  ),
                                                ),
                                              ),
                                            ],
                                          ),
                                        ),
                                        const SizedBox(height: 16),
                                        Text(
                                          _cameraModes[_selectedModeIndex] == 'BURST'
                                              ? 'Instant Freeze Burst'
                                              : (_captureProgress < 1.0 ? 'Hold still...' : 'Enhancing...'),
                                          style: const TextStyle(
                                            color: Colors.white,
                                            fontSize: 16,
                                            fontWeight: FontWeight.w700,
                                            letterSpacing: 0.5,
                                          ),
                                        ),
                                        const SizedBox(height: 6),
                                        Text(
                                          _cameraModes[_selectedModeIndex] == 'BURST'
                                              ? 'Freezing motion with rapid sensor keyframe fusion'
                                              : (_camera2Service.onnxLoaded
                                                  ? 'Running the LumaCam model on the RAW photo'
                                                  : 'Integrating multi-frame exposure & Lucky Imaging'),
                                          style: const TextStyle(
                                            color: Colors.white70,
                                            fontSize: 11,
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                              ),

                            // Shutter Flash Overlay
                            if (_showShutterFlash)
                              Positioned.fill(
                                child: Container(
                                  color: Colors.white.withValues(alpha: 0.85),
                                ),
                              ),

                            // Performance Matrix HUD Overlay
                            if (_isHudVisible && !_isCapturing)
                              Positioned(
                                top: 12,
                                left: 0,
                                right: 0,
                                child: MetricsHudOverlay(metrics: currentMetrics),
                              ),

                            // Sensor capability badge
                            if (!_isCapturing)
                              Positioned(
                                top: _isHudVisible ? 122 : 12,
                                left: 12,
                                child: Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                                  decoration: BoxDecoration(
                                    color: Colors.black.withValues(alpha: 0.65),
                                    borderRadius: BorderRadius.circular(12),
                                    border: Border.all(color: GCamColors.accentGreen.withValues(alpha: 0.6)),
                                  ),
                                  child: Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      const Icon(Icons.lens_blur_rounded, color: GCamColors.accentGreen, size: 12),
                                      const SizedBox(width: 4),
                                      Text(
                                        _camera2Service.isRawSupported ? 'RAW_SENSOR • Level 3' : 'Camera2 Standard',
                                        style: const TextStyle(
                                          color: GCamColors.textPrimary,
                                          fontSize: 10,
                                          fontWeight: FontWeight.bold,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                              ),

                            // Tactile Vertical Exposure Slider (Right Edge)
                            if (!_isCapturing)
                              Positioned(
                                right: 12,
                                bottom: 24,
                                child: GCamExposureSlider(
                                  alphaValue: _exposureAlpha,
                                  onChanged: (val) {
                                    setState(() => _exposureAlpha = val);
                                    _camera2Service.setExposureAlpha(val);
                                  },
                                ),
                              ),

                            // Interactive Zoom Pills (1x, 2x)
                            if (!_isCapturing)
                              Positioned(
                                bottom: 12,
                                left: 0,
                                right: 0,
                                child: Center(
                                  child: Container(
                                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                                    decoration: BoxDecoration(
                                      color: Colors.black.withValues(alpha: 0.6),
                                      borderRadius: BorderRadius.circular(16),
                                    ),
                                    child: Row(
                                      mainAxisSize: MainAxisSize.min,
                                      children: [
                                        _buildZoomPill('1x', 1.0),
                                        const SizedBox(width: 4),
                                        _buildZoomPill('2x', 2.0),
                                      ],
                                    ),
                                  ),
                                ),
                              ),
                          ],
                        );
                      },
                    ),
                  ),
                ),
              ),
            ),

            // 2b. PRO Mode Manual ISO & Shutter Control Strip
            if (isProMode) _buildProControls(),

            // 3. Camera Mode Carousel
            const SizedBox(height: 6),
            GCamModeCarousel(
              modes: _cameraModes,
              selectedIndex: _selectedModeIndex,
              onModeSelected: (idx) {
                setState(() => _selectedModeIndex = idx);
                // Return cleanly to Auto-Exposure when leaving PRO mode
                if (_cameraModes[idx] != 'PRO' && _isManualExposure) {
                  _applyManualExposure(manual: false);
                }
              },
            ),
            const SizedBox(height: 12),

            // 4. Bottom Shutter Controls Bar
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 12),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  // Saved Gallery Thumbnail
                  GestureDetector(
                    onTap: _handleGalleryTap,
                    child: Semantics(
                      label: 'Open Gallery',
                      button: true,
                      child: Container(
                        width: 52,
                        height: 52,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          border: Border.all(
                            color: _lastSavedUri != null ? GCamColors.accentGreen : Colors.white30,
                            width: 2,
                          ),
                          image: DecorationImage(
                            image: _lastCapturedBytes != null
                                ? MemoryImage(_lastCapturedBytes!) as ImageProvider
                                : AssetImage(currentPair['after']!),
                            fit: BoxFit.cover,
                          ),
                        ),
                      ),
                    ),
                  ),

                  // Center GCam Shutter Button
                  GCamShutterButton(
                    onPressed: _handleShutterPress,
                    isProcessing: _isCapturing,
                  ),

                  // ISP Toggle Button
                  IconButton(
                    iconSize: 32,
                    icon: Icon(
                      _useIspPipeline ? Icons.auto_fix_high_rounded : Icons.auto_fix_normal_rounded,
                      color: _useIspPipeline ? GCamColors.accentAmber : GCamColors.textSecondary,
                    ),
                    tooltip: 'Toggle Flagship ISP Color Science',
                    onPressed: () {
                      setState(() => _useIspPipeline = !_useIspPipeline);
                      ScaffoldMessenger.of(context).showSnackBar(
                        SnackBar(
                          content: Text(
                            _useIspPipeline
                                ? 'Flagship ISP: Lucky Imaging + Edge Pop Active'
                                : 'Flagship ISP: Bypassed (Raw Anchor Decode)',
                          ),
                          duration: const Duration(seconds: 1),
                        ),
                      );
                    },
                  ),
                ],
              ),
            ),
            const SizedBox(height: 8),
          ],
        ),
      ),
    );
  }

  Widget _buildProControls() {
    final minIso = _camera2Service.minIso.toDouble();
    final maxIso = _camera2Service.maxIso.toDouble();
    return Container(
      margin: const EdgeInsets.symmetric(horizontal: 14, vertical: 4),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      decoration: BoxDecoration(
        color: GCamColors.surface,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.white12),
      ),
      child: Row(
        children: [
          GestureDetector(
            key: const Key('pro_manual_toggle'),
            onTap: () => _applyManualExposure(manual: !_isManualExposure),
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              decoration: BoxDecoration(
                color: _isManualExposure ? GCamColors.accentAmber : Colors.white12,
                borderRadius: BorderRadius.circular(12),
              ),
              child: Text(
                _isManualExposure ? 'MAN' : 'AUTO',
                style: TextStyle(
                  color: _isManualExposure ? Colors.black : Colors.white,
                  fontSize: 10,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  'ISO $_manualIso',
                  style: const TextStyle(color: GCamColors.textSecondary, fontSize: 10, fontWeight: FontWeight.w600),
                ),
                SliderTheme(
                  data: SliderTheme.of(context).copyWith(
                    trackHeight: 2,
                    thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 6),
                  ),
                  child: Slider(
                    value: _manualIso.toDouble().clamp(minIso, maxIso),
                    min: minIso,
                    max: maxIso,
                    activeColor: GCamColors.accentAmber,
                    inactiveColor: Colors.white24,
                    onChanged: (val) => _applyManualExposure(manual: true, iso: val.round()),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  _formatShutter(_manualExposureTimeNs),
                  style: const TextStyle(color: GCamColors.textSecondary, fontSize: 10, fontWeight: FontWeight.w600),
                ),
                SliderTheme(
                  data: SliderTheme.of(context).copyWith(
                    trackHeight: 2,
                    thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 6),
                  ),
                  child: Slider(
                    value: _exposureToSlider(_manualExposureTimeNs),
                    min: 0.0,
                    max: 1.0,
                    activeColor: GCamColors.accentBlue,
                    inactiveColor: Colors.white24,
                    onChanged: (val) => _applyManualExposure(manual: true, exposureTimeNs: _sliderToExposure(val)),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildZoomPill(String label, double zoom) {
    final isSelected = (_selectedZoom - zoom).abs() < 0.05;
    return GestureDetector(
      onTap: () => _handleZoomChange(zoom),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
        decoration: BoxDecoration(
          color: isSelected ? Colors.white24 : Colors.transparent,
          borderRadius: BorderRadius.circular(12),
        ),
        child: Text(
          label,
          style: TextStyle(
            color: isSelected ? Colors.white : Colors.white60,
            fontSize: 11,
            fontWeight: isSelected ? FontWeight.bold : FontWeight.normal,
          ),
        ),
      ),
    );
  }
}
