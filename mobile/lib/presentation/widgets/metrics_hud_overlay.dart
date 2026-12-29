import 'package:flutter/material.dart';
import '../../core/constants/gcam_colors.dart';
import '../../core/models/benchmark_metrics.dart';

/// Real-time Glassmorphism HUD Overlay displaying measured Camera2 hardware telemetry.
class MetricsHudOverlay extends StatelessWidget {
  final BenchmarkMetrics metrics;

  const MetricsHudOverlay({
    super.key,
    required this.metrics,
  });

  @override
  Widget build(BuildContext context) {
    final latencyText =
        metrics.latencyMs != null ? '${metrics.latencyMs!.toStringAsFixed(0)} ms' : '--';
    final fpsText = metrics.fps > 0 ? metrics.fps.toStringAsFixed(0) : '--';
    final isoText = metrics.iso != null ? '${metrics.iso}' : 'AUTO';

    return Container(
      margin: const EdgeInsets.symmetric(horizontal: 16),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.72),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.white.withValues(alpha: 0.18), width: 1.0),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withValues(alpha: 0.4),
            blurRadius: 10,
          ),
        ],
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Row(
                children: [
                  Container(
                    width: 8,
                    height: 8,
                    decoration: BoxDecoration(
                      color: metrics.isLiveHardware ? GCamColors.accentGreen : GCamColors.accentAmber,
                      shape: BoxShape.circle,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    metrics.activeDevice,
                    style: const TextStyle(
                      color: GCamColors.textPrimary,
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ],
              ),
              Text(
                metrics.pipelineLabel,
                style: const TextStyle(
                  color: GCamColors.accentBlue,
                  fontSize: 10,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          const Divider(height: 1, color: Colors.white12),
          const SizedBox(height: 8),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceAround,
            children: [
              _buildStat('LATENCY', latencyText, GCamColors.accentAmber),
              _buildStat('FPS', fpsText, GCamColors.accentGreen),
              _buildStat('ISO', isoText, GCamColors.accentBlue),
              _buildStat('SHUTTER', metrics.formattedShutter, GCamColors.accentAmber),
              _buildStat('ZOOM', '${metrics.zoomRatio.toStringAsFixed(1)}x', GCamColors.textPrimary),
            ],
          ),
          const SizedBox(height: 8),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
            decoration: BoxDecoration(
              color: Colors.white.withValues(alpha: 0.08),
              borderRadius: BorderRadius.circular(8),
            ),
            child: Row(
              children: [
                const Icon(Icons.tune_rounded, color: GCamColors.accentAmber, size: 14),
                const SizedBox(width: 6),
                Expanded(
                  child: Text(
                    'ISP: ${metrics.ispStage}',
                    style: const TextStyle(
                      color: GCamColors.textSecondary,
                      fontSize: 10,
                      fontWeight: FontWeight.w500,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 6),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
            decoration: BoxDecoration(
              color: (metrics.isLiveHardware ? GCamColors.accentGreen : GCamColors.accentAmber)
                  .withValues(alpha: 0.12),
              borderRadius: BorderRadius.circular(6),
              border: Border.all(
                color: (metrics.isLiveHardware ? GCamColors.accentGreen : GCamColors.accentAmber)
                    .withValues(alpha: 0.4),
              ),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(
                  metrics.isLiveHardware ? Icons.sensors_rounded : Icons.science_rounded,
                  color: metrics.isLiveHardware ? GCamColors.accentGreen : GCamColors.accentAmber,
                  size: 12,
                ),
                const SizedBox(width: 6),
                Text(
                  metrics.isLiveHardware
                      ? 'LIVE CAMERA2 • MEASURED TELEMETRY'
                      : 'DEMO SIMULATOR • NO HARDWARE ATTACHED',
                  style: TextStyle(
                    color: metrics.isLiveHardware ? GCamColors.accentGreen : GCamColors.accentAmber,
                    fontSize: 9,
                    fontWeight: FontWeight.w800,
                    letterSpacing: 0.5,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildStat(String label, String value, Color color) {
    return Column(
      children: [
        Text(
          label,
          style: const TextStyle(
            color: GCamColors.textTertiary,
            fontSize: 9,
            fontWeight: FontWeight.w700,
            letterSpacing: 0.5,
          ),
        ),
        const SizedBox(height: 2),
        Text(
          value,
          style: TextStyle(
            color: color,
            fontSize: 12,
            fontWeight: FontWeight.w800,
          ),
        ),
      ],
    );
  }
}
