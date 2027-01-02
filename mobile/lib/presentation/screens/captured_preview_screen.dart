import 'dart:typed_data';
import 'package:flutter/material.dart';
import '../../core/constants/gcam_colors.dart';
import '../../core/services/camera2_service.dart';
import '../widgets/before_after_slider.dart';

/// Screen displayed immediately after shutter capture.
/// Shows real measured capture telemetry (latency, frame count, mean luma, ISO/shutter)
/// and only renders PSNR/SSIM when a reference ground-truth measurement is supplied.
class CapturedPreviewScreen extends StatefulWidget {
  final Uint8List? imageBytes;
  final Uint8List? beforeBytes;
  final double initialAlpha;
  final double? latencyMs;
  final double? psnr;
  final double? ssim;
  final int framesIntegrated;
  final double? meanLuma;
  final double zoomRatio;
  final int? iso;
  final int? exposureTimeNs;
  final bool isRaw;
  final bool ispApplied;

  /// 'MODEL' when the neural network made the photo, 'ISP_BURST' for the classic multi-frame filter.
  final String? pipeline;
  final ValueChanged<String>? onPhotoSaved;

  const CapturedPreviewScreen({
    super.key,
    this.imageBytes,
    this.beforeBytes,
    required this.initialAlpha,
    this.latencyMs,
    this.psnr,
    this.ssim,
    this.framesIntegrated = 0,
    this.meanLuma,
    this.zoomRatio = 1.0,
    this.iso,
    this.exposureTimeNs,
    required this.isRaw,
    this.ispApplied = true,
    this.pipeline,
    this.onPhotoSaved,
  });

  @override
  State<CapturedPreviewScreen> createState() => _CapturedPreviewScreenState();
}

class _CapturedPreviewScreenState extends State<CapturedPreviewScreen> {
  late double _currentAlpha;
  bool _showSplitComparison = true;
  bool _isSaving = false;

  @override
  void initState() {
    super.initState();
    _currentAlpha = widget.initialAlpha;
  }

  String _formatShutter(int? ns) {
    if (ns == null || ns <= 0) return 'AUTO';
    final sec = ns / 1e9;
    if (sec >= 0.5) return '${sec.toStringAsFixed(1)}s';
    return '1/${(1.0 / sec).round()}s';
  }

  void _handleSave() async {
    if (_isSaving) return;
    setState(() => _isSaving = true);

    try {
      final bytesToSave = widget.imageBytes;
      if (bytesToSave != null && bytesToSave.isNotEmpty) {
        final service = Camera2Service();
        final fileName = 'LumaCam_${widget.pipeline == 'MODEL' ? 'AI' : 'ISP'}_${DateTime.now().millisecondsSinceEpoch}';
        final savedUri = await service.saveImageToGallery(bytesToSave, title: fileName);
        if (savedUri != null) {
          widget.onPhotoSaved?.call(savedUri);
        }

        if (mounted) {
          setState(() => _isSaving = false);
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              backgroundColor: GCamColors.surfaceElevated,
              content: Row(
                children: [
                  const Icon(Icons.check_circle_rounded, color: GCamColors.accentGreen, size: 18),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      savedUri != null
                          ? 'Saved to Gallery: Pictures/LumaCam/$fileName.jpg'
                          : 'Saved to Pictures/LumaCam',
                      style: const TextStyle(color: GCamColors.textPrimary, fontSize: 12),
                    ),
                  ),
                ],
              ),
              duration: const Duration(seconds: 3),
            ),
          );
        }
      } else {
        await Future.delayed(const Duration(milliseconds: 200));
        if (mounted) {
          setState(() => _isSaving = false);
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(
              backgroundColor: GCamColors.surfaceElevated,
              content: Text(
                'Demo preview (no live capture bytes to save)',
                style: TextStyle(color: GCamColors.textPrimary, fontSize: 12),
              ),
              duration: Duration(seconds: 2),
            ),
          );
        }
      }
    } catch (e) {
      if (mounted) {
        setState(() => _isSaving = false);
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            backgroundColor: Colors.redAccent,
            content: Text('Save error: $e'),
          ),
        );
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final brightnessScale = (_currentAlpha / 100.0).clamp(0.6, 2.0);
    final primaryMetricText = (widget.psnr != null && widget.ssim != null)
        ? 'PSNR: ${widget.psnr!.toStringAsFixed(1)} dB | SSIM: ${widget.ssim!.toStringAsFixed(3)}'
        : 'Frames: ${widget.framesIntegrated} | Luma: ${widget.meanLuma != null ? widget.meanLuma!.toStringAsFixed(1) : '--'} | Zoom: ${widget.zoomRatio.toStringAsFixed(1)}x';

    final latencyLabel =
        widget.latencyMs != null ? '${widget.latencyMs!.toStringAsFixed(1)} ms' : 'Simulator';
    final exposureInfo = widget.iso != null
        ? ' | ISO ${widget.iso} • ${_formatShutter(widget.exposureTimeNs)}'
        : '';
    final fromModel = widget.pipeline == 'MODEL';
    final ispLabel = '${fromModel ? 'AI Model | ' : ''}${widget.ispApplied ? 'ISP On' : 'ISP Bypassed'}';

    return Scaffold(
      backgroundColor: GCamColors.backgroundDark,
      body: SafeArea(
        child: Column(
          children: [
            _buildTopBar(context),
            Expanded(
              child: Stack(
                fit: StackFit.expand,
                children: [
                  Center(
                    child: _showSplitComparison
                        ? BeforeAfterSlider(
                            beforeImageBytes: widget.beforeBytes,
                            afterImageBytes: widget.imageBytes,
                            beforeImagePath: 'assets/samples/dark_raw.png',
                            afterImagePath: 'assets/samples/lumacam_isp.png',
                            beforeLabel: 'SENSOR BASELINE',
                            afterLabel: fromModel ? 'LUMACAM AI MODEL' : (widget.ispApplied ? 'BURST ISP (NO AI)' : 'RAW ANCHOR'),
                          )
                        : ColorFiltered(
                            colorFilter: ColorFilter.matrix([
                              brightnessScale, 0, 0, 0, 0,
                              0, brightnessScale, 0, 0, 0,
                              0, 0, brightnessScale, 0, 0,
                              0, 0, 0, 1, 0,
                            ]),
                            child: widget.imageBytes != null
                                ? Image.memory(
                                    widget.imageBytes!,
                                    fit: BoxFit.contain,
                                  )
                                : Image.asset(
                                    'assets/samples/lumacam_isp.png',
                                    fit: BoxFit.contain,
                                  ),
                          ),
                  ),

                  // Measured Telemetry Badge (Top-Left)
                  Positioned(
                    top: 16,
                    left: 16,
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.75),
                        borderRadius: BorderRadius.circular(20),
                        border: Border.all(color: GCamColors.accentYellow.withValues(alpha: 0.5)),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              const Icon(Icons.auto_fix_high_rounded, color: GCamColors.accentYellow, size: 14),
                              const SizedBox(width: 6),
                              Text(
                                primaryMetricText,
                                style: const TextStyle(
                                  color: GCamColors.textPrimary,
                                  fontSize: 11,
                                  fontWeight: FontWeight.bold,
                                ),
                              ),
                            ],
                          ),
                          const SizedBox(height: 2),
                          Text(
                            'Latency: $latencyLabel$exposureInfo | $ispLabel',
                            style: const TextStyle(
                              color: GCamColors.textSecondary,
                              fontSize: 10,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),

                  // Post-Capture Exposure Slider (Right Edge)
                  Positioned(
                    right: 16,
                    bottom: 24,
                    top: 80,
                    child: Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
                        const Icon(Icons.wb_sunny_rounded, color: GCamColors.accentYellow, size: 16),
                        const SizedBox(height: 8),
                        Expanded(
                          child: RotatedBox(
                            quarterTurns: 3,
                            child: SliderTheme(
                              data: SliderTheme.of(context).copyWith(
                                trackHeight: 3,
                                thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 7),
                                activeTrackColor: GCamColors.accentYellow,
                                inactiveTrackColor: Colors.white24,
                                thumbColor: Colors.white,
                              ),
                              child: Slider(
                                value: _currentAlpha,
                                min: 10.0,
                                max: 300.0,
                                onChanged: (val) => setState(() => _currentAlpha = val),
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          '${_currentAlpha.toInt()}x',
                          style: const TextStyle(
                            color: GCamColors.textPrimary,
                            fontSize: 10,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
            _buildBottomBar(context),
          ],
        ),
      ),
    );
  }

  Widget _buildTopBar(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          IconButton(
            icon: const Icon(Icons.arrow_back_ios_new_rounded, color: GCamColors.textPrimary),
            onPressed: () => Navigator.pop(context),
          ),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
            decoration: BoxDecoration(
              color: GCamColors.surfaceElevated,
              borderRadius: BorderRadius.circular(20),
            ),
            child: Row(
              children: [
                Icon(
                  _showSplitComparison ? Icons.compare_rounded : Icons.photo_rounded,
                  color: GCamColors.accentGreen,
                  size: 16,
                ),
                const SizedBox(width: 6),
                Text(
                  _showSplitComparison ? 'Split Comparison' : 'Enhanced Photo',
                  style: const TextStyle(
                    color: GCamColors.textPrimary,
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
          ),
          IconButton(
            icon: Icon(
              _showSplitComparison ? Icons.view_sidebar_rounded : Icons.splitscreen_rounded,
              color: GCamColors.textPrimary,
            ),
            tooltip: 'Toggle Split Comparison',
            onPressed: () => setState(() => _showSplitComparison = !_showSplitComparison),
          ),
        ],
      ),
    );
  }

  Widget _buildBottomBar(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
      decoration: const BoxDecoration(
        color: GCamColors.surface,
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceEvenly,
        children: [
          OutlinedButton.icon(
            style: OutlinedButton.styleFrom(
              side: const BorderSide(color: Colors.white24),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
              padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
            ),
            icon: const Icon(Icons.refresh_rounded, color: GCamColors.textPrimary, size: 18),
            label: const Text('Retake', style: TextStyle(color: GCamColors.textPrimary)),
            onPressed: () => Navigator.pop(context),
          ),
          ElevatedButton.icon(
            style: ElevatedButton.styleFrom(
              backgroundColor: GCamColors.accentGreen,
              foregroundColor: Colors.black,
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
              padding: const EdgeInsets.symmetric(horizontal: 28, vertical: 12),
            ),
            icon: _isSaving
                ? const SizedBox(
                    width: 16,
                    height: 16,
                    child: CircularProgressIndicator(color: Colors.black, strokeWidth: 2),
                  )
                : const Icon(Icons.file_download_rounded, size: 18),
            label: Text(_isSaving ? 'Saving...' : 'Save Photo', style: const TextStyle(fontWeight: FontWeight.bold)),
            onPressed: _isSaving ? null : _handleSave,
          ),
        ],
      ),
    );
  }
}
