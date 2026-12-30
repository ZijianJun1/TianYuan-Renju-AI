import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tianyuan_mobile/main.dart';
import 'package:tianyuan_mobile/widgets/ios/ios_group.dart';
import 'package:tianyuan_mobile/widgets/ios/liquid_jelly.dart';

void main() {
  testWidgets('TianYuan renders all 4 tabs, full-width glass segments, smooth transitions & zero overflow', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(393 * 3, 852 * 3);
    tester.view.devicePixelRatio = 3.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    await tester.pumpWidget(const TianYuanMobileApp());
    await tester.pump(const Duration(milliseconds: 350));

    // Verify EVERY HoshiGlassSegment across all 4 pages has full width (> 200px, never collapsed!)
    for (final finder in [
      find.byType(HoshiGlassSegment<dynamic>),
    ]) {
      for (final el in finder.evaluate()) {
        final box = el.renderObject as RenderBox?;
        if (box != null && box.hasSize) {
          expect(box.size.width, greaterThan(200.0));
        }
      }
    }

    // Tab 0: Arena defaults to empty 2-player board
    expect(find.text('天元连珠'), findsOneWidget);
    expect(find.text('黑方玩家'), findsOneWidget);
    expect(find.text('空白棋盘 · 首手天元 H8'), findsOneWidget);

    // Fast tap segment -> verify mode switches AND droplet ALWAYS settles completely back to resting state!
    await tester.tap(find.text('人机对弈').last);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 450));
    await tester.pump(const Duration(milliseconds: 500));
    expect(find.text('我方执黑'), findsOneWidget);
    expect(find.byKey(const ValueKey('segment_optical_lens')), findsNothing);

    await tester.tap(find.text('AI 斗蛐蛐').last);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 450));
    await tester.pump(const Duration(milliseconds: 500));
    expect(find.text('开始观战'), findsOneWidget);
    expect(find.byKey(const ValueKey('segment_optical_lens')), findsNothing);

    // Tab 1: Library — verify its segment is full width (> 250px) AND Arena's ACTUAL animated opacity reached 0.0!
    await tester.tap(find.text('棋谱').last);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 350));
    final libSegBox = tester.renderObject<RenderBox>(find.byType(HoshiGlassSegment<int>).first);
    expect(libSegBox.size.width, greaterThan(250.0));
    final tab0Op = tester.widget<AnimatedOpacity>(find.byKey(const ValueKey('tab_page_opacity_0')));
    final tab1Op = tester.widget<AnimatedOpacity>(find.byKey(const ValueKey('tab_page_opacity_1')));
    expect(tab0Op.opacity, 0.0);
    expect(tab1Op.opacity, 1.0);
    // Verify the actual RenderAnimatedOpacity finished animating to 0.0 (not frozen at 1.0 by TickerMode!)
    final tab0Render = tester.renderObject(find.descendant(
      of: find.byKey(const ValueKey('tab_page_opacity_0')),
      matching: find.byType(FadeTransition),
    ).first);
    expect((tab0Render as dynamic).opacity.value, closeTo(0.0, 0.01));

    // Tab 2: Academy — verify its segment is full width (> 250px)
    await tester.tap(find.text('开局').last);
    await tester.pump(const Duration(milliseconds: 450));
    final acaSegBox = tester.renderObject<RenderBox>(find.byType(HoshiGlassSegment<int>).last);
    expect(acaSegBox.size.width, greaterThan(250.0));

    // Tab 3: Settings — verify dark/light segment is full width (> 250px) & theme transitions run cleanly
    await tester.tap(find.byIcon(CupertinoIcons.gear_alt));
    await tester.pump(const Duration(milliseconds: 450));
    final setSegBox = tester.renderObject<RenderBox>(find.byType(HoshiGlassSegment<bool>).first);
    expect(setSegBox.size.width, greaterThan(250.0));

    await tester.tap(find.text('星海 · 深空'));
    await tester.pump(const Duration(milliseconds: 300));
    await tester.tap(find.text('晴空 · 樱花'));
    await tester.pump(const Duration(milliseconds: 550));
  });

  testWidgets('LiquidJellyController stays within Apple HIG restrained bounds & honors reduceMotion', (
    WidgetTester tester,
  ) async {
    final jelly = LiquidJellyController(vsync: const TestVSync(), initialPos: 0.0);
    addTearDown(jelly.dispose);

    // Simulate aggressive swipe + edge rubber-band pull + impact
    jelly.samplePosition(2.0, explicitVelocity: 18.0);
    jelly.setEdgeTension(-0.85);
    jelly.triggerImpact(strength: 1.5);
    await tester.pump(const Duration(milliseconds: 32));

    final g = jelly.computeGeometry(gain: 1.0, reduceMotion: false);
    expect(g.scaleX, inInclusiveRange(0.93, 1.17));
    expect(g.scaleY, inInclusiveRange(0.90, 1.05));
    expect(g.lagShiftPx.abs(), lessThanOrEqualTo(6.0));

    // Releasing edge pull cleanly settles back toward rest
    jelly.setEdgeTension(0.0);
    await tester.pump(const Duration(milliseconds: 600));

    // Reduce Motion returns exact identity geometry
    final reduced = jelly.computeGeometry(gain: 1.0, reduceMotion: true);
    expect(reduced.scaleX, 1.0);
    expect(reduced.scaleY, 1.0);
    expect(reduced.lagShiftPx, 0.0);
  });

  testWidgets('Segmented slider rubber-bands past left/right borders and rebounds cleanly on release', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(393 * 3, 852 * 3);
    tester.view.devicePixelRatio = 3.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    await tester.pumpWidget(const TianYuanMobileApp());
    await tester.pump(const Duration(milliseconds: 350));

    final segFinder = find.ancestor(
      of: find.text('双人对弈').last,
      matching: find.byWidgetPredicate((w) => w is HoshiGlassSegment),
    ).first;
    final segRect = tester.getRect(segFinder);

    // 1. Press on left segment ("双人对弈") and pull past the left edge!
    final start = Offset(segRect.left + 45, segRect.center.dy);
    final gesture = await tester.startGesture(start);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 60));
    await gesture.moveTo(Offset(segRect.left - 45, segRect.center.dy));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 80));

    // Droplet lens must smoothly overhang past the left border (not frozen at segRect.left!)
    final lensRect = tester.getRect(find.byKey(const ValueKey('segment_optical_lens')));
    expect(lensRect.left, lessThan(segRect.left));

    // 2. Immediately pull back right from the edge — zero dead-zone stuck feel!
    await gesture.moveTo(Offset(segRect.center.dx, segRect.center.dy));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 80));
    final pulledOutRect = tester.getRect(find.byKey(const ValueKey('segment_optical_lens')));
    expect(pulledOutRect.center.dx, greaterThan(lensRect.center.dx + 40.0));

    // 3. Release and confirm smooth elastic spring-back & complete settle
    await gesture.up();
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 600));
    await tester.pump(const Duration(milliseconds: 400));
    expect(find.byKey(const ValueKey('segment_optical_lens')), findsNothing);
  });
}
