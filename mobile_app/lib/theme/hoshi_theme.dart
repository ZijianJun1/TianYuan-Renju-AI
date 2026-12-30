import 'dart:math' as math;
import 'package:cupertino_ui/cupertino_ui.dart';

enum HoshiSceneTheme { opal, starsea, sakura, monochrome }

/// Concentric Squircle & Capsule geometry tokens.
abstract final class HoshiRadii {
  static const double xs = 10.0;
  static const double sm = 14.0;
  static const double media = 14.0;
  static const double group = 20.0;
  static const double card = 24.0;
  static const double controlTile = 26.0;
  static const double sheet = 34.0;
  static const double pill = 999.0;

  static RoundedSuperellipseBorder squircle(
    double radius, {
    BorderSide side = BorderSide.none,
  }) {
    return RoundedSuperellipseBorder(
      borderRadius: BorderRadius.circular(radius),
      side: side,
    );
  }
}

/// Dynamic Type scale: PingFang SC (400/500/600/700) + SF Pro Display fallback.
abstract final class HoshiType {
  static const String primaryFont = 'PingFangSC';
  static const List<String> fallbackFonts = [
    'SFProDisplay',
    'PingFang SC',
    '.SF Pro Display',
    '.SF Pro Text',
  ];

  static TextStyle _base(
    Color color,
    double size,
    FontWeight weight, {
    double? letterSpacing,
    double? height,
    bool tabular = false,
  }) {
    return TextStyle(
      fontFamily: primaryFont,
      fontFamilyFallback: fallbackFonts,
      color: color,
      fontSize: size,
      fontWeight: weight,
      letterSpacing: letterSpacing,
      height: height,
      decoration: TextDecoration.none,
      fontFeatures: tabular ? const [FontFeature.tabularFigures()] : null,
    );
  }

  static TextStyle largeTitle(Color c) =>
      _base(c, 32, FontWeight.w700, letterSpacing: -0.6, height: 1.14);
  static TextStyle title1(Color c) =>
      _base(c, 26, FontWeight.w700, letterSpacing: -0.45, height: 1.18);
  static TextStyle title2(Color c) =>
      _base(c, 21, FontWeight.w700, letterSpacing: -0.35, height: 1.22);
  static TextStyle title3(Color c) =>
      _base(c, 19, FontWeight.w600, letterSpacing: -0.25, height: 1.24);
  static TextStyle headline(Color c) =>
      _base(c, 17, FontWeight.w600, letterSpacing: -0.22, height: 1.28);
  static TextStyle body(Color c, {FontWeight weight = FontWeight.w400, bool tabular = false}) =>
      _base(c, 17, weight, letterSpacing: -0.18, height: 1.34, tabular: tabular);
  static TextStyle callout(Color c, {FontWeight weight = FontWeight.w400, bool tabular = false}) =>
      _base(c, 15.5, weight, letterSpacing: -0.12, height: 1.34, tabular: tabular);
  static TextStyle subhead(Color c, {FontWeight weight = FontWeight.w400, bool tabular = false}) =>
      _base(c, 14, weight, letterSpacing: -0.05, height: 1.32, tabular: tabular);
  static TextStyle footnote(Color c, {FontWeight weight = FontWeight.w400, bool tabular = false}) =>
      _base(c, 13, weight, height: 1.30, tabular: tabular);
  static TextStyle caption1(Color c, {FontWeight weight = FontWeight.w500, bool tabular = false}) =>
      _base(c, 12, weight, height: 1.25, tabular: tabular);
  static TextStyle caption2(Color c, {FontWeight weight = FontWeight.w600, bool tabular = false}) =>
      _base(c, 11, weight, letterSpacing: 0.04, height: 1.18, tabular: tabular);
}

class HoshiPalette {
  final HoshiSceneTheme scene;
  final String themeName;
  final String shortLabel;
  final bool dark;

  final Color canvas;
  final Color groupedCanvas;
  final Color surface;
  final Color surfaceTranslucent;
  final Color surfaceSecondary;
  final Color surfaceElevated;
  final Color pressHighlight;

  final Color glassFill;
  final Color glassControlTile;
  final Color glassBorder;
  final Color glassRim;
  final Color prismCool;
  final Color prismWarm;
  final Color navBarBg;

  final Color label;
  final Color secondaryLabel;
  final Color tertiaryLabel;
  final Color separator;

  final Color accent;
  final Color onAccent;
  final Color auroraA;
  final Color auroraB;
  final Color auroraC;

  final Color green;
  final Color orange;
  final Color red;
  final Color indigo;
  final Color pink;
  final Color teal;
  final Color purple;

  const HoshiPalette({
    required this.scene,
    required this.themeName,
    required this.shortLabel,
    required this.dark,
    required this.canvas,
    required this.groupedCanvas,
    required this.surface,
    required this.surfaceTranslucent,
    required this.surfaceSecondary,
    required this.surfaceElevated,
    required this.pressHighlight,
    required this.glassFill,
    required this.glassControlTile,
    required this.glassBorder,
    required this.glassRim,
    required this.prismCool,
    required this.prismWarm,
    required this.navBarBg,
    required this.label,
    required this.secondaryLabel,
    required this.tertiaryLabel,
    required this.separator,
    required this.accent,
    required this.onAccent,
    required this.auroraA,
    required this.auroraB,
    required this.auroraC,
    required this.green,
    required this.orange,
    required this.red,
    required this.indigo,
    required this.pink,
    required this.teal,
    required this.purple,
  });

  Color get accentSoft => accent.withValues(alpha: dark ? 0.22 : 0.12);

  bool get hasScenicBackdrop =>
      scene == HoshiSceneTheme.starsea || scene == HoshiSceneTheme.sakura;

  /// Smooth color interpolation for silky dark/light and cross-theme transitions (zero harsh flash!).
  static HoshiPalette lerp(HoshiPalette a, HoshiPalette b, double t) {
    if (t <= 0.0) return a;
    if (t >= 1.0) return b;
    Color lc(Color x, Color y) => Color.lerp(x, y, t) ?? y;
    final useB = t >= 0.5;
    return HoshiPalette(
      scene: useB ? b.scene : a.scene,
      themeName: useB ? b.themeName : a.themeName,
      shortLabel: useB ? b.shortLabel : a.shortLabel,
      dark: useB ? b.dark : a.dark,
      canvas: lc(a.canvas, b.canvas),
      groupedCanvas: lc(a.groupedCanvas, b.groupedCanvas),
      surface: lc(a.surface, b.surface),
      surfaceTranslucent: lc(a.surfaceTranslucent, b.surfaceTranslucent),
      surfaceSecondary: lc(a.surfaceSecondary, b.surfaceSecondary),
      surfaceElevated: lc(a.surfaceElevated, b.surfaceElevated),
      pressHighlight: lc(a.pressHighlight, b.pressHighlight),
      glassFill: lc(a.glassFill, b.glassFill),
      glassControlTile: lc(a.glassControlTile, b.glassControlTile),
      glassBorder: lc(a.glassBorder, b.glassBorder),
      glassRim: lc(a.glassRim, b.glassRim),
      prismCool: lc(a.prismCool, b.prismCool),
      prismWarm: lc(a.prismWarm, b.prismWarm),
      navBarBg: lc(a.navBarBg, b.navBarBg),
      label: lc(a.label, b.label),
      secondaryLabel: lc(a.secondaryLabel, b.secondaryLabel),
      tertiaryLabel: lc(a.tertiaryLabel, b.tertiaryLabel),
      separator: lc(a.separator, b.separator),
      accent: lc(a.accent, b.accent),
      onAccent: lc(a.onAccent, b.onAccent),
      auroraA: lc(a.auroraA, b.auroraA),
      auroraB: lc(a.auroraB, b.auroraB),
      auroraC: lc(a.auroraC, b.auroraC),
      green: lc(a.green, b.green),
      orange: lc(a.orange, b.orange),
      red: lc(a.red, b.red),
      indigo: lc(a.indigo, b.indigo),
      pink: lc(a.pink, b.pink),
      teal: lc(a.teal, b.teal),
      purple: lc(a.purple, b.purple),
    );
  }

  static HoshiPalette resolve(HoshiSceneTheme scene, bool dark) {
    final green = dark ? const Color(0xFF30D158) : const Color(0xFF34C759);
    final orange = dark ? const Color(0xFFFF9F0A) : const Color(0xFFFF9500);
    final red = dark ? const Color(0xFFFF453A) : const Color(0xFFFF3B30);
    final indigo = dark ? const Color(0xFF5E5CE6) : const Color(0xFF5856D6);
    final pink = dark ? const Color(0xFFFF375F) : const Color(0xFFFF2D55);
    final teal = dark ? const Color(0xFF40C8E0) : const Color(0xFF00A3D7);
    final purple = dark ? const Color(0xFFBF5AF2) : const Color(0xFFAF52DE);

    switch (scene) {
      case HoshiSceneTheme.starsea:
        return HoshiPalette(
          scene: scene,
          themeName: '星海 · 深空',
          shortLabel: '星海',
          dark: dark,
          canvas: dark ? const Color(0xFF030816) : const Color(0xFFEEF5FF),
          groupedCanvas: dark ? const Color(0xFF040919) : const Color(0xFFE9F2FF),
          surface: dark ? const Color(0xB8111B30) : const Color(0xDEFFFFFF),
          surfaceTranslucent: dark ? const Color(0xCC131F36) : const Color(0xE8FFFFFF),
          surfaceSecondary: dark ? const Color(0xCC1D2B46) : const Color(0xDCE2ECFC),
          surfaceElevated: dark ? const Color(0xC816233B) : const Color(0xECFFFFFF),
          pressHighlight: dark ? const Color(0x1EFFFFFF) : const Color(0x0D004098),
          glassFill: dark ? const Color(0x88131E33) : const Color(0xB8F5F9FF),
          glassControlTile: dark ? const Color(0x881C2A44) : const Color(0xC2FFFFFF),
          glassBorder: dark ? const Color(0x368CC6FF) : const Color(0xA6FFFFFF),
          glassRim: const Color(0xFFFFFFFF),
          prismCool: const Color(0xFF5AC8FA),
          prismWarm: const Color(0xFF8CAEFF),
          navBarBg: dark ? const Color(0xB0030816) : const Color(0xC2EEF5FF),
          label: dark ? const Color(0xFFFFFFFF) : const Color(0xFF0A162B),
          secondaryLabel: dark ? const Color(0xFF96A7C4) : const Color(0xFF516380),
          tertiaryLabel: dark ? const Color(0xFF60718E) : const Color(0xFF8494AE),
          separator: dark ? const Color(0x2899C2FF) : const Color(0x1C0C244D),
          accent: dark ? const Color(0xFF389BFF) : const Color(0xFF007AFF),
          onAccent: const Color(0xFFFFFFFF),
          auroraA: dark ? const Color(0xFF1A78FF) : const Color(0xFF5EB5FF),
          auroraB: dark ? const Color(0xFF5E5CE6) : const Color(0xFF9E92FF),
          auroraC: dark ? const Color(0xFF2CC8E6) : const Color(0xFF7CE8F5),
          green: green,
          orange: orange,
          red: red,
          indigo: indigo,
          pink: pink,
          teal: teal,
          purple: purple,
        );

      case HoshiSceneTheme.sakura:
        return HoshiPalette(
          scene: scene,
          themeName: '晴空 · 樱花',
          shortLabel: '樱花',
          dark: dark,
          canvas: dark ? const Color(0xFF140710) : const Color(0xFFFFF2F7),
          groupedCanvas: dark ? const Color(0xFF150811) : const Color(0xFFFDECF2),
          surface: dark ? const Color(0xBC24121D) : const Color(0xDEFFFFFF),
          surfaceTranslucent: dark ? const Color(0xCC281420) : const Color(0xE8FFFFFF),
          surfaceSecondary: dark ? const Color(0xCC351C2B) : const Color(0xDCF7DFE9),
          surfaceElevated: dark ? const Color(0xC82C1624) : const Color(0xECFFFFFF),
          pressHighlight: dark ? const Color(0x1EFFFFFF) : const Color(0x0E9C1E52),
          glassFill: dark ? const Color(0x882B1623) : const Color(0xBAFFF6F9),
          glassControlTile: dark ? const Color(0x88381E2E) : const Color(0xC2FFFFFF),
          glassBorder: dark ? const Color(0x38FFA3C7) : const Color(0xA8FFFFFF),
          glassRim: const Color(0xFFFFFFFF),
          prismCool: const Color(0xFF90D8FF),
          prismWarm: const Color(0xFFFF88B8),
          navBarBg: dark ? const Color(0xB0140710) : const Color(0xC2FFF2F7),
          label: dark ? const Color(0xFFFFFFFF) : const Color(0xFF26101B),
          secondaryLabel: dark ? const Color(0xFFC3A1B3) : const Color(0xFF7C5669),
          tertiaryLabel: dark ? const Color(0xFF876778) : const Color(0xFFA98899),
          separator: dark ? const Color(0x28FFADC9) : const Color(0x1D8C2853),
          accent: dark ? const Color(0xFFFF5C98) : const Color(0xFFE02B6E),
          onAccent: const Color(0xFFFFFFFF),
          auroraA: dark ? const Color(0xFFFF4D8D) : const Color(0xFFFF96C4),
          auroraB: dark ? const Color(0xFF945CFF) : const Color(0xFF8CCFFF),
          auroraC: dark ? const Color(0xFFFF90B5) : const Color(0xFFFFC5DC),
          green: green,
          orange: orange,
          red: red,
          indigo: indigo,
          pink: pink,
          teal: teal,
          purple: purple,
        );

      case HoshiSceneTheme.monochrome:
        return HoshiPalette(
          scene: scene,
          themeName: dark ? '素简 · 暮夜' : '素简 · 白昼',
          shortLabel: '素简',
          dark: dark,
          canvas: dark ? const Color(0xFF000000) : const Color(0xFFFFFFFF),
          groupedCanvas: dark ? const Color(0xFF000000) : const Color(0xFFF2F2F7),
          surface: dark ? const Color(0xFF1C1C1E) : const Color(0xFFF5F5F7),
          surfaceTranslucent: dark ? const Color(0xDF1C1C1E) : const Color(0xF0F5F5F7),
          surfaceSecondary: dark ? const Color(0xFF2C2C2E) : const Color(0xFFE5E5EA),
          surfaceElevated: dark ? const Color(0xFF242426) : const Color(0xFFFFFFFF),
          pressHighlight: dark ? const Color(0x1CFFFFFF) : const Color(0x0D000000),
          glassFill: dark ? const Color(0x941F1F22) : const Color(0xC2F7F7FA),
          glassControlTile: dark ? const Color(0x882E2E32) : const Color(0xC4F4F4F7),
          glassBorder: dark ? const Color(0x30FFFFFF) : const Color(0xA6FFFFFF),
          glassRim: const Color(0xFFFFFFFF),
          prismCool: const Color(0xFFC4CCD9),
          prismWarm: const Color(0xFFD9D5DE),
          navBarBg: dark ? const Color(0xB8000000) : const Color(0xC8FFFFFF),
          label: dark ? const Color(0xFFFFFFFF) : const Color(0xFF000000),
          secondaryLabel: dark ? const Color(0xFF8E8E93) : const Color(0xFF636366),
          tertiaryLabel: dark ? const Color(0xFF636366) : const Color(0xFF8E8E93),
          separator: dark ? const Color(0x2EFFFFFF) : const Color(0x1F000000),
          accent: dark ? const Color(0xFFFFFFFF) : const Color(0xFF1C1C1E),
          onAccent: dark ? const Color(0xFF000000) : const Color(0xFFFFFFFF),
          auroraA: dark ? const Color(0xFF5A6070) : const Color(0xFFBDC3D1),
          auroraB: dark ? const Color(0xFF3C404C) : const Color(0xFFDCE0EA),
          auroraC: dark ? const Color(0xFF4B505E) : const Color(0xFFCFD4E0),
          green: green,
          orange: orange,
          red: red,
          indigo: indigo,
          pink: pink,
          teal: teal,
          purple: purple,
        );

      case HoshiSceneTheme.opal:
        return HoshiPalette(
          scene: scene,
          themeName: '欧泊 · 纯净',
          shortLabel: '欧泊',
          dark: dark,
          canvas: dark ? const Color(0xFF000000) : const Color(0xFFFFFFFF),
          groupedCanvas: dark ? const Color(0xFF000000) : const Color(0xFFF2F2F7),
          surface: dark ? const Color(0xFF1C1C1E) : const Color(0xFFF5F5F7),
          surfaceTranslucent: dark ? const Color(0xE01C1C1E) : const Color(0xF0F5F5F8),
          surfaceSecondary: dark ? const Color(0xFF2C2C2E) : const Color(0xFFE9E9EE),
          surfaceElevated: dark ? const Color(0xFF242426) : const Color(0xFFFFFFFF),
          pressHighlight: dark ? const Color(0x1CFFFFFF) : const Color(0x0D000000),
          glassFill: dark ? const Color(0x941C1C20) : const Color(0xC2F7F7FA),
          glassControlTile: dark ? const Color(0x88303036) : const Color(0xC8F2F2F7),
          glassBorder: dark ? const Color(0x34FFFFFF) : const Color(0xA6FFFFFF),
          glassRim: const Color(0xFFFFFFFF),
          prismCool: const Color(0xFF64D2FF),
          prismWarm: const Color(0xFFE9A8FF),
          navBarBg: dark ? const Color(0xB8000000) : const Color(0xC8FFFFFF),
          label: dark ? const Color(0xFFFFFFFF) : const Color(0xFF000000),
          secondaryLabel: dark ? const Color(0xFF8E8E93) : const Color(0xFF636366),
          tertiaryLabel: dark ? const Color(0xFF636366) : const Color(0xFF8E8E93),
          separator: dark ? const Color(0x2EFFFFFF) : const Color(0x1D000000),
          accent: dark ? const Color(0xFF0A84FF) : const Color(0xFF007AFF),
          onAccent: const Color(0xFFFFFFFF),
          auroraA: dark ? const Color(0xFF0A84FF) : const Color(0xFF5AC8FA),
          auroraB: dark ? const Color(0xFF5E5CE6) : const Color(0xFF9C8CFF),
          auroraC: dark ? const Color(0xFFFF375F) : const Color(0xFFFF9EC7),
          green: green,
          orange: orange,
          red: red,
          indigo: indigo,
          pink: pink,
          teal: teal,
          purple: purple,
        );
    }
  }

  CupertinoThemeData toCupertinoTheme() {
    return CupertinoThemeData(
      brightness: dark ? Brightness.dark : Brightness.light,
      primaryColor: accent,
      primaryContrastingColor: onAccent,
      scaffoldBackgroundColor: canvas,
      barBackgroundColor: navBarBg,
      textTheme: CupertinoTextThemeData(
        primaryColor: accent,
        textStyle: HoshiType.body(label),
        actionTextStyle: HoshiType.body(accent),
        navTitleTextStyle: HoshiType.headline(label),
        navLargeTitleTextStyle: HoshiType.largeTitle(label),
        navActionTextStyle: HoshiType.body(accent),
        tabLabelTextStyle: HoshiType.caption2(secondaryLabel),
      ),
    );
  }
}

/// Atmospheric Canvas Backdrop:
/// - `opal` & `monochrome`: Pure clean OLED #000000 / crisp #FFFFFF canvas.
/// - `starsea`: Deep cosmic aurora nebula + delicate twinkling starfield.
/// - `sakura`: Luminous sunlit/twilight cherry-blossom wash + softly drifting sculpted petals.
class HoshiCanvasBackground extends StatefulWidget {
  final HoshiPalette pal;
  final Widget child;
  final bool grouped;

  const HoshiCanvasBackground({
    super.key,
    required this.pal,
    required this.child,
    this.grouped = false,
  });

  @override
  State<HoshiCanvasBackground> createState() => _HoshiCanvasBackgroundState();
}

class _HoshiCanvasBackgroundState extends State<HoshiCanvasBackground>
    with SingleTickerProviderStateMixin {
  late final AnimationController _ambientCtrl;

  @override
  void initState() {
    super.initState();
    _ambientCtrl = AnimationController(
      vsync: this,
      duration: const Duration(seconds: 26),
    );
    if (widget.pal.hasScenicBackdrop) {
      _ambientCtrl.repeat();
    }
  }

  @override
  void didUpdateWidget(covariant HoshiCanvasBackground oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.pal.hasScenicBackdrop && !_ambientCtrl.isAnimating) {
      _ambientCtrl.repeat();
    } else if (!widget.pal.hasScenicBackdrop && _ambientCtrl.isAnimating) {
      _ambientCtrl.stop();
    }
  }

  @override
  void dispose() {
    _ambientCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final pal = widget.pal;
    final Widget backdropLayer = pal.hasScenicBackdrop
        ? RepaintBoundary(
            key: ValueKey('scenic_${pal.scene.name}_${pal.dark}'),
            child: AnimatedBuilder(
              animation: _ambientCtrl,
              builder: (_, _) => CustomPaint(
                painter: _ScenicBackdropPainter(
                  pal: pal,
                  t: _ambientCtrl.value,
                ),
              ),
            ),
          )
        : ColoredBox(
            key: ValueKey('flat_${widget.grouped}'),
            color: widget.grouped ? pal.groupedCanvas : pal.canvas,
          );

    return Stack(
      fit: StackFit.expand,
      children: [
        // Smooth 520ms cross-fade between Opal / StarSea / Sakura / Monochrome & Dark/Light!
        Positioned.fill(
          child: AnimatedSwitcher(
            duration: const Duration(milliseconds: 520),
            switchInCurve: Curves.easeInOutCubic,
            switchOutCurve: Curves.easeInOutCubic,
            layoutBuilder: (currentChild, previousChildren) => Stack(
              fit: StackFit.expand,
              children: [
                ...previousChildren,
                ?currentChild,
              ],
            ),
            child: backdropLayer,
          ),
        ),
        widget.child,
      ],
    );
  }
}

class _ScenicBackdropPainter extends CustomPainter {
  final HoshiPalette pal;
  final double t;

  const _ScenicBackdropPainter({required this.pal, required this.t});

  @override
  void paint(Canvas canvas, Size size) {
    final rect = Offset.zero & size;
    if (pal.scene == HoshiSceneTheme.starsea) {
      _paintStarSea(canvas, size, rect);
    } else if (pal.scene == HoshiSceneTheme.sakura) {
      _paintSakura(canvas, size, rect);
    }
  }

  void _paintStarSea(Canvas canvas, Size size, Rect rect) {
    final dark = pal.dark;
    // 1. Celestial base sky gradient
    final bgGrad = LinearGradient(
      begin: Alignment.topLeft,
      end: Alignment.bottomRight,
      colors: dark
          ? const [Color(0xFF040B1D), Color(0xFF081938), Color(0xFF030712)]
          : const [Color(0xFFE4F0FF), Color(0xFFF3F8FF), Color(0xFFE5ECFF)],
      stops: const [0.0, 0.48, 1.0],
    );
    canvas.drawRect(rect, Paint()..shader = bgGrad.createShader(rect));

    // 2. Soft cosmic nebula / aurora halos (gently breathing)
    final drift = math.sin(t * math.pi * 2) * 0.04;
    void drawOrb(Offset rel, double rad, Color col, double alpha) {
      final c = Offset(size.width * (rel.dx + drift), size.height * rel.dy);
      final r = size.width * rad;
      canvas.drawCircle(
        c,
        r,
        Paint()
          ..shader = RadialGradient(
            colors: [col.withValues(alpha: alpha), col.withValues(alpha: 0.0)],
          ).createShader(Rect.fromCircle(center: c, radius: r)),
      );
    }

    drawOrb(const Offset(0.16, 0.14), 0.72, pal.auroraA, dark ? 0.30 : 0.24);
    drawOrb(const Offset(0.86, 0.32), 0.68, pal.auroraB, dark ? 0.26 : 0.20);
    drawOrb(const Offset(0.45, 0.86), 0.78, pal.auroraC, dark ? 0.18 : 0.18);

    // 3. Deterministic twinkling starfield
    final starColor = dark ? const Color(0xFFFFFFFF) : const Color(0xFF2B6CE8);
    for (int i = 0; i < 64; i++) {
      final h1 = _hash(i * 13 + 7);
      final h2 = _hash(i * 29 + 3);
      final h3 = _hash(i * 47 + 11);
      final sx = h1 * size.width;
      final sy = h2 * size.height;
      final twinkle = 0.45 + 0.55 * math.sin((t * 2 + h3) * math.pi * 2);
      final rad = (0.7 + h3 * 1.45);
      final alpha = (dark ? 0.78 : 0.30) * twinkle;

      canvas.drawCircle(
        Offset(sx, sy),
        rad,
        Paint()..color = starColor.withValues(alpha: alpha),
      );

      // 8 signature 4-point celestial sparkles
      if (i % 8 == 0) {
        final arm = 4.5 + h3 * 5.5;
        final p = Paint()
          ..color = (dark ? const Color(0xFFBCE6FF) : const Color(0xFF3E84FF))
              .withValues(alpha: alpha * 0.85)
          ..strokeWidth = 0.85
          ..strokeCap = StrokeCap.round;
        canvas.drawLine(Offset(sx - arm, sy), Offset(sx + arm, sy), p);
        canvas.drawLine(Offset(sx, sy - arm), Offset(sx, sy + arm), p);
      }
    }
  }

  void _paintSakura(Canvas canvas, Size size, Rect rect) {
    final dark = pal.dark;
    // 1. Romantic cherry-blossom sky gradient
    final bgGrad = LinearGradient(
      begin: Alignment.topCenter,
      end: Alignment.bottomCenter,
      colors: dark
          ? const [Color(0xFF1D0A16), Color(0xFF2A1021), Color(0xFF10050C)]
          : const [Color(0xFFFFE5F0), Color(0xFFFFF5F9), Color(0xFFEBF4FF)],
      stops: const [0.0, 0.52, 1.0],
    );
    canvas.drawRect(rect, Paint()..shader = bgGrad.createShader(rect));

    // 2. Luminous blossom bokeh halos
    final sway = math.sin(t * math.pi * 2) * 0.035;
    void drawBokeh(Offset rel, double rad, Color col, double alpha) {
      final c = Offset(size.width * (rel.dx + sway), size.height * rel.dy);
      final r = size.width * rad;
      canvas.drawCircle(
        c,
        r,
        Paint()
          ..shader = RadialGradient(
            colors: [col.withValues(alpha: alpha), col.withValues(alpha: 0.0)],
          ).createShader(Rect.fromCircle(center: c, radius: r)),
      );
    }

    drawBokeh(const Offset(0.82, 0.12), 0.72, pal.auroraA, dark ? 0.28 : 0.30);
    drawBokeh(const Offset(0.14, 0.38), 0.65, pal.auroraB, dark ? 0.20 : 0.26);
    drawBokeh(const Offset(0.68, 0.84), 0.74, pal.auroraC, dark ? 0.22 : 0.28);

    // 3. Delicate drifting sakura petals (18 smooth organic petal silhouettes)
    for (int i = 0; i < 18; i++) {
      final seedX = _hash(i * 17 + 5);
      final seedY = _hash(i * 31 + 13);
      final speed = 0.65 + _hash(i * 43 + 9) * 0.7;
      final sizeScale = 5.5 + _hash(i * 53 + 2) * 6.5;

      final py = ((seedY + t * speed) % 1.15 - 0.08) * size.height;
      final px = (seedX * size.width) +
          math.sin((t * 2 + seedY * 4) * math.pi) * (18.0 + sizeScale * 1.4);
      final rot = (t * 2 * math.pi * (i.isEven ? 1 : -1)) + seedX * 6.28;

      canvas.save();
      canvas.translate(px, py);
      canvas.rotate(rot);

      final path = Path()
        ..moveTo(0, -sizeScale)
        ..cubicTo(sizeScale * 0.85, -sizeScale * 0.55, sizeScale * 0.72, sizeScale * 0.55, 0, sizeScale * 0.88)
        ..cubicTo(-sizeScale * 0.72, sizeScale * 0.55, -sizeScale * 0.85, -sizeScale * 0.55, 0, -sizeScale)
        ..close();

      final petalAlpha = dark ? (0.16 + _hash(i * 7) * 0.18) : (0.28 + _hash(i * 7) * 0.26);
      final petalCol = i % 3 == 0
          ? (dark ? const Color(0xFFFFB2D0) : const Color(0xFFFF8AB7))
          : (dark ? const Color(0xFFFF7AA9) : const Color(0xFFFFB3D0));
      canvas.drawPath(
        path,
        Paint()
          ..shader = LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [
              petalCol.withValues(alpha: petalAlpha),
              const Color(0xFFFFFFFF).withValues(alpha: petalAlpha * 0.55),
            ],
          ).createShader(Rect.fromCircle(center: Offset.zero, radius: sizeScale)),
      );
      canvas.restore();
    }
  }

  static double _hash(int n) {
    final x = math.sin(n * 127.1 + 311.7) * 43758.5453;
    return x - x.floorToDouble();
  }

  @override
  bool shouldRepaint(covariant _ScenicBackdropPainter old) =>
      old.t != t || old.pal.scene != pal.scene || old.pal.dark != pal.dark;
}

/// Native bouncing scroll behavior across mobile & desktop preview.
class HoshiIosScrollBehavior extends CupertinoScrollBehavior {
  const HoshiIosScrollBehavior();

  @override
  ScrollPhysics getScrollPhysics(BuildContext context) {
    return const BouncingScrollPhysics(parent: AlwaysScrollableScrollPhysics());
  }
}
