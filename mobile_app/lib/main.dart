import 'dart:math' as math;
import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'core/renju_controller.dart';
import 'screens/academy_screen.dart';
import 'screens/arena_screen.dart';
import 'screens/library_screen.dart';
import 'screens/settings_screen.dart';
import 'theme/hoshi_theme.dart';
import 'widgets/ios/ios_glass.dart';
import 'widgets/ios/ios_tab_bar.dart';
import 'widgets/ios/ios_toast.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setEnabledSystemUIMode(SystemUiMode.edgeToEdge);
  await HoshiGlassEngine.warmUp();
  runApp(const TianYuanMobileApp());
}

class TianYuanMobileApp extends StatefulWidget {
  const TianYuanMobileApp({super.key});

  @override
  State<TianYuanMobileApp> createState() => _TianYuanMobileAppState();
}

class _TianYuanMobileAppState extends State<TianYuanMobileApp>
    with SingleTickerProviderStateMixin {
  final RenjuController _ctrl = RenjuController();
  late final AnimationController _themeAnim;
  late HoshiPalette _fromPal;
  late HoshiPalette _toPal;

  @override
  void initState() {
    super.initState();
    _fromPal = _ctrl.targetPalette;
    _toPal = _ctrl.targetPalette;
    _themeAnim = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 420),
      value: 1.0,
    );
    _ctrl.addListener(_onCtrlChanged);
    _ctrl.init();
  }

  void _onCtrlChanged() {
    final next = _ctrl.targetPalette;
    if (next.scene != _toPal.scene || next.dark != _toPal.dark) {
      final curT = Curves.easeInOutCubic.transform(_themeAnim.value);
      _fromPal = HoshiPalette.lerp(_fromPal, _toPal, curT);
      _toPal = next;
      _themeAnim
        ..value = 0.0
        ..forward();
    }
  }

  @override
  void dispose() {
    _ctrl.removeListener(_onCtrlChanged);
    _themeAnim.dispose();
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: Listenable.merge([_ctrl, _themeAnim]),
      builder: (context, _) {
        final t = Curves.easeInOutCubic.transform(_themeAnim.value);
        final pal = HoshiPalette.lerp(_fromPal, _toPal, t);
        _ctrl.updateAnimatedPalette(pal);

        SystemChrome.setSystemUIOverlayStyle(
          SystemUiOverlayStyle(
            statusBarColor: const Color(0x00000000),
            statusBarIconBrightness: pal.dark ? Brightness.light : Brightness.dark,
            statusBarBrightness: pal.dark ? Brightness.dark : Brightness.light,
            systemNavigationBarColor: const Color(0x00000000),
            systemNavigationBarDividerColor: const Color(0x00000000),
            systemNavigationBarIconBrightness: pal.dark ? Brightness.light : Brightness.dark,
            systemNavigationBarContrastEnforced: false,
            systemStatusBarContrastEnforced: false,
          ),
        );

        return CupertinoApp(
          title: '天元 · 国际连珠',
          debugShowCheckedModeBanner: false,
          theme: pal.toCupertinoTheme(),
          scrollBehavior: const HoshiIosScrollBehavior(),
          builder: (context, child) {
            return MediaQuery.withClampedTextScaling(
              minScaleFactor: 0.90,
              maxScaleFactor: 1.12,
              child: _ResponsivePhonePreviewHost(
                ctrl: _ctrl,
                child: child ?? const SizedBox.shrink(),
              ),
            );
          },
          home: _RootShell(ctrl: _ctrl),
        );
      },
    );
  }
}

class _RootShell extends StatefulWidget {
  final RenjuController ctrl;
  const _RootShell({required this.ctrl});

  @override
  State<_RootShell> createState() => _RootShellState();
}

class _RootShellState extends State<_RootShell> {
  final GlobalKey _backdropKey = GlobalKey();

  @override
  Widget build(BuildContext context) {
    final ctrl = widget.ctrl;
    final pal = ctrl.palette;
    final pages = [
      ArenaScreen(ctrl: ctrl),
      LibraryScreen(ctrl: ctrl),
      AcademyScreen(ctrl: ctrl),
      SettingsScreen(ctrl: ctrl),
    ];

    return CupertinoPageScaffold(
      backgroundColor: pal.canvas,
      child: Stack(
        clipBehavior: Clip.none,
        children: [
          // Live Scene RepaintBoundary sampled directly by the Liquid Glass Droplet GLSL shader!
          // Smooth Apple-style cross-fade + micro-slide page transition while preserving every page's live state!
          Positioned.fill(
            child: RepaintBoundary(
              key: _backdropKey,
              child: HoshiCanvasBackground(
                pal: pal,
                grouped: ctrl.currentTab == 3,
                child: Stack(
                  fit: StackFit.expand,
                  children: List.generate(pages.length, (i) {
                    final active = i == ctrl.currentTab;
                    final slideDx = active ? 0.0 : (i < ctrl.currentTab ? -0.028 : 0.028);
                    return IgnorePointer(
                      ignoring: !active,
                      child: AnimatedOpacity(
                        key: ValueKey('tab_page_opacity_$i'),
                        duration: const Duration(milliseconds: 200),
                        curve: Curves.easeOutCubic,
                        opacity: active ? 1.0 : 0.0,
                        child: AnimatedSlide(
                          duration: const Duration(milliseconds: 230),
                          curve: Curves.easeOutCubic,
                          offset: Offset(slideDx, 0),
                          child: TickerMode(
                            enabled: active,
                            child: pages[i],
                          ),
                        ),
                      ),
                    );
                  }),
                ),
              ),
            ),
          ),

          // Bottom scroll edge atmospheric fade
          Positioned(
            left: 0,
            right: 0,
            bottom: 0,
            height: 112,
            child: IgnorePointer(
              child: DecoratedBox(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    begin: Alignment.topCenter,
                    end: Alignment.bottomCenter,
                    colors: [
                      pal.canvas.withValues(alpha: 0.0),
                      pal.canvas.withValues(alpha: pal.dark ? 0.50 : 0.36),
                      pal.canvas.withValues(alpha: pal.dark ? 0.90 : 0.84),
                    ],
                    stops: const [0.0, 0.58, 1.0],
                  ),
                ),
              ),
            ),
          ),

          // Dynamic Island-style centered floating Liquid Glass toast
          Positioned(
            left: 0,
            right: 0,
            top: 0,
            child: HoshiDynamicToast(
              pal: pal,
              message: ctrl.bannerMessage,
              isError: ctrl.bannerIsError,
              onDismiss: ctrl.clearBanner,
            ),
          ),

          // Floating Split Liquid Glass Navigation Dock with generous bottom hover margin
          Positioned(
            left: 16,
            right: 16,
            bottom: math.max(18.0, MediaQuery.of(context).padding.bottom + 12.0),
            child: HoshiGlassTabBar(
              pal: pal,
              backdropKey: _backdropKey,
              currentIndex: ctrl.currentTab,
              onTap: ctrl.setTab,
              detachedIcon: CupertinoIcons.gear_alt,
              detachedActiveIcon: CupertinoIcons.gear_alt_fill,
              detachedSemanticsLabel: '设置',
              detachedActive: ctrl.currentTab == 3,
              onDetachedTap: () => ctrl.setTab(3),
              items: [
                const HoshiTabItemSpec(
                  icon: CupertinoIcons.square_grid_3x2,
                  activeIcon: CupertinoIcons.square_grid_3x2_fill,
                  label: '对弈',
                ),
                HoshiTabItemSpec(
                  icon: CupertinoIcons.book,
                  activeIcon: CupertinoIcons.book_fill,
                  label: '棋谱',
                  badge: ctrl.savedGames.length,
                ),
                const HoshiTabItemSpec(
                  icon: CupertinoIcons.compass,
                  activeIcon: CupertinoIcons.compass_fill,
                  label: '开局',
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

/// Titanium iPhone 16 Pro Bezel + Dynamic Island host when opened wide on desktop browser;
/// edge-to-edge full-screen native layout on Android phone and 440x910 Chrome --app preview window!
class _ResponsivePhonePreviewHost extends StatelessWidget {
  final RenjuController ctrl;
  final Widget child;

  const _ResponsivePhonePreviewHost({
    required this.ctrl,
    required this.child,
  });

  @override
  Widget build(BuildContext context) {
    final pal = ctrl.palette;
    return LayoutBuilder(
      builder: (context, constraints) {
        // Real Android phone / foldable / tablet (!kIsWeb): ALWAYS full-bleed edge-to-edge (zero fake bezel or white margins!)
        if (!kIsWeb) {
          if (constraints.maxWidth <= 560) {
            return child;
          }
          return ColoredBox(
            color: pal.canvas,
            child: Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 500),
                child: child,
              ),
            ),
          );
        }
        if (constraints.maxWidth <= 540) {
          return child;
        }
        final frameW = (constraints.maxWidth - 28).clamp(360.0, 412.0);
        final frameH = (constraints.maxHeight - 28).clamp(640.0, 868.0);
        final outerShape = HoshiRadii.squircle(52);
        final innerShape = HoshiRadii.squircle(45);
        final mq = MediaQuery.of(context);
        final now = DateTime.now();
        final timeStr =
            '${now.hour.toString().padLeft(2, '0')}:${now.minute.toString().padLeft(2, '0')}';

        return ColoredBox(
          color: pal.dark ? const Color(0xFF0A0A0C) : const Color(0xFFE5E5EA),
          child: Center(
            child: Container(
              width: frameW + 14,
              height: frameH + 14,
              padding: const EdgeInsets.all(7),
              decoration: ShapeDecoration(
                color: pal.dark ? const Color(0xFF2C2C2E) : const Color(0xFF1C1C1E),
                shape: outerShape,
                shadows: [
                  BoxShadow(
                    color: const Color(0xFF000000).withValues(alpha: 0.42),
                    blurRadius: 48,
                    offset: const Offset(0, 18),
                  ),
                ],
              ),
              child: ClipPath(
                clipper: ShapeBorderClipper(shape: innerShape),
                child: MediaQuery(
                  data: mq.copyWith(
                    size: Size(frameW, frameH),
                    padding: const EdgeInsets.only(top: 44, bottom: 20),
                    viewPadding: const EdgeInsets.only(top: 44, bottom: 20),
                  ),
                  child: Stack(
                    children: [
                      Positioned.fill(child: child),
                      Positioned(
                        top: 0,
                        left: 0,
                        right: 0,
                        height: 44,
                        child: IgnorePointer(
                          child: Padding(
                            padding: const EdgeInsets.symmetric(horizontal: 24),
                            child: Row(
                              children: [
                                Text(
                                  timeStr,
                                  style: HoshiType.subhead(
                                    pal.label,
                                    weight: FontWeight.w600,
                                    tabular: true,
                                  ),
                                ),
                                const Spacer(),
                                Container(
                                  width: 104,
                                  height: 27,
                                  decoration: const ShapeDecoration(
                                    color: Color(0xFF000000),
                                    shape: StadiumBorder(),
                                  ),
                                ),
                                const Spacer(),
                                Icon(CupertinoIcons.wifi, size: 14, color: pal.label),
                                const SizedBox(width: 5),
                                Icon(CupertinoIcons.battery_100, size: 18, color: pal.label),
                              ],
                            ),
                          ),
                        ),
                      ),
                      Positioned(
                        bottom: 6,
                        left: 0,
                        right: 0,
                        child: IgnorePointer(
                          child: Center(
                            child: Container(
                              width: 126,
                              height: 4.5,
                              decoration: ShapeDecoration(
                                color: pal.label.withValues(alpha: 0.30),
                                shape: const StadiumBorder(),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}
