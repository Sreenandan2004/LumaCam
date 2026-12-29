import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lumacam/main.dart';
import 'package:lumacam/presentation/widgets/gcam_exposure_slider.dart';
import 'package:lumacam/presentation/widgets/gcam_shutter_button.dart';
import 'package:lumacam/presentation/widgets/metrics_hud_overlay.dart';

void main() {
  testWidgets('LumaCam GCam UI Smoke Test and Interactive Controls', (WidgetTester tester) async {
    await tester.pumpWidget(const LumaCamApp());
    await tester.pump();

    // 1. Verify Top Bar Branding & Modes
    expect(find.text('LUMACAM AI'), findsOneWidget);
    expect(find.text('BURST'), findsOneWidget);
    expect(find.text('NIGHT SIGHT'), findsOneWidget);
    expect(find.text('PRO'), findsOneWidget);

    // 2. Verify Core Controls & Honest Telemetry HUD (no fake PSNR)
    expect(find.byType(GCamShutterButton), findsOneWidget);
    expect(find.byType(GCamExposureSlider), findsOneWidget);
    expect(find.byType(MetricsHudOverlay), findsOneWidget);
    expect(find.textContaining('LATENCY'), findsOneWidget);
    expect(find.textContaining('ZOOM'), findsOneWidget);
    expect(find.textContaining('SHUTTER'), findsOneWidget);
    expect(find.textContaining('28.92'), findsNothing);

    // 3. Test Interactive Zoom Pills (1x -> 2x)
    expect(find.text('1.0x'), findsOneWidget);
    await tester.tap(find.text('2x'));
    await tester.pump();
    expect(find.text('2.0x'), findsOneWidget);

    // 4. Test Mode Switching & PRO Manual Controls Strip
    await tester.tap(find.text('BURST'));
    await tester.pump();
    expect(find.byKey(const Key('pro_manual_toggle')), findsNothing);

    await tester.tap(find.text('PRO'));
    await tester.pump();
    expect(find.byKey(const Key('pro_manual_toggle')), findsOneWidget);
    expect(find.text('ISO 400'), findsOneWidget);

    // Toggle manual mode
    await tester.tap(find.byKey(const Key('pro_manual_toggle')));
    await tester.pump();
    expect(find.text('MAN'), findsOneWidget);

    // 5. Test HUD Toggle
    final hudButton = find.byTooltip('Toggle Performance Matrix HUD');
    expect(hudButton, findsOneWidget);
    await tester.tap(hudButton);
    await tester.pump();
    expect(find.byType(MetricsHudOverlay), findsNothing);
    await tester.tap(hudButton);
    await tester.pump();
    expect(find.byType(MetricsHudOverlay), findsOneWidget);
  });

  testWidgets('LumaCam Shutter Press and Honest Captured Preview Telemetry', (WidgetTester tester) async {
    await tester.pumpWidget(const LumaCamApp());
    await tester.pump();

    await tester.tap(find.byType(GCamShutterButton));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 2600));
    await tester.pumpAndSettle();

    // Verify navigation and absence of fabricated PSNR/SSIM on simulator capture
    expect(find.text('Split Comparison'), findsOneWidget);
    expect(find.text('Save Photo'), findsOneWidget);
    expect(find.text('Retake'), findsOneWidget);
    expect(find.textContaining('Frames: 0'), findsOneWidget);
    expect(find.textContaining('Latency: Simulator'), findsOneWidget);
    expect(find.textContaining('28.92'), findsNothing);

    await tester.tap(find.text('Retake'));
    await tester.pumpAndSettle();
    expect(find.byType(GCamShutterButton), findsOneWidget);
  });
}
