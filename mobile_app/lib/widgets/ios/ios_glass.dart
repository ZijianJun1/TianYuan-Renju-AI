import 'dart:math' as math;
import 'dart:ui' as ui;
import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/services.dart';
import '../../theme/hoshi_theme.dart';
import 'ios_press_scale.dart';

/// Runtime loader for the custom GLSL Liquid Glass optical refraction shaders.
abstract final class HoshiGlassEngine {
  static ui.FragmentProgram? _program;
  static ui.FragmentProgram? _dropletProgram;
  static bool _loading = false;

  static ui.FragmentProgram? get program => _program;
  static ui.FragmentProgram? get dropletProgram => _dropletProgram;

  static Future<void> warmUp() async {
    if ((_program != null && _dropletProgram != null) || _loading) return;
    _loading = true;
    try {
      _program ??= await ui.FragmentProgram.fromAsset('assets/shaders/liquid_glass.frag');
    } catch (_) {
      _program = null;
    }
    try {
      _dropletProgram ??= await ui.FragmentProgram.fromAsset('assets/shaders/droplet_lens.frag');
    } catch (_) {
      _dropletProgram = null;
    }
    _loading = false;
  }
}

enum HoshiGlassVariant {
  /// Floating iOS 26 Liquid Glass chrome (Tab Bar, Detached Circle, Fused Header Pill, Mini-Player).
  regular,

  /// Clean elevated surface (Settings groups, Form containers, Control Center secondary tiles).
  surface,

  /// Accent-tinted optical glass (Primary CTA capsules, Active badges).
  tinted,

  /// Crystal-clear magnifying droplet lens (iOS 26 Tab Bar active drag bubble — frames 00:03..00:05).
  droplet,

  /// Smoky Control Center frosted tile (frame 00:07).
  controlTile,
}

/// Authentic iOS 26 Liquid Glass optical primitive calibrated directly against real iOS 26 frames:
/// - Impeller GPU GLSL edge refraction + optional convex magnification + subtle RGB prism dispersion
/// - High-clarity smoky dark / crystal light translucent tint
/// - Razor-sharp 45-degree dual-corner diagonal specular bevel rim
class HoshiLiquidGlass extends StatelessWidget {
  final HoshiPalette pal;
  final Widget child;
  final double radius;
  final EdgeInsetsGeometry? padding;
  final double blurSigma;
  final Color? tintColor;
  final HoshiGlassVariant variant;
  final bool elevatedShadow;
  final double magnify;

  const HoshiLiquidGlass({
    super.key,
    required this.pal,
    required this.child,
    this.radius = HoshiRadii.pill,
    this.padding,
    this.blurSigma = 24,
    this.tintColor,
    this.variant = HoshiGlassVariant.regular,
    this.elevatedShadow = true,
    this.magnify = 0.0,
  });

  ui.ImageFilter _buildFilter(double effectiveRadius) {
    final sigma = variant == HoshiGlassVariant.droplet ? 2.5 : blurSigma;
    final blur = ui.ImageFilter.blur(
      sigmaX: sigma,
      sigmaY: sigma,
      tileMode: TileMode.mirror,
    );
    final prog = HoshiGlassEngine.program;
    final useShader = (variant == HoshiGlassVariant.regular ||
            variant == HoshiGlassVariant.droplet ||
            variant == HoshiGlassVariant.controlTile) &&
        prog != null &&
        ui.ImageFilter.isShaderFilterSupported;
    if (useShader) {
      final isDrop = variant == HoshiGlassVariant.droplet;
      final shader = prog.fragmentShader()
        ..setFloat(2, effectiveRadius) // uRadius
        ..setFloat(3, pal.dark ? 1.0 : 0.0) // uDarkMode
        ..setFloat(4, isDrop ? 9.5 : 7.5) // uRefraction (monotonic non-folding)
        ..setFloat(5, isDrop ? 1.1 : 0.8) // uDispersion (subtle Fresnel rim)
        ..setFloat(6, isDrop ? (magnify > 0 ? magnify : 0.048) : magnify); // uMagnify
      return ui.ImageFilter.compose(
        outer: ui.ImageFilter.shader(shader),
        inner: blur,
      );
    }
    return blur;
  }

  @override
  Widget build(BuildContext context) {
    final isCapsule = radius >= 900;
    final shape = isCapsule ? const StadiumBorder() : HoshiRadii.squircle(radius);
    final effectiveR = isCapsule ? 32.0 : radius;
    final highContrast = MediaQuery.highContrastOf(context);

    // Apple HIG accessibility (`liquid-glass.md › Flutter`): fall back to crisp elevated fill on High Contrast
    if (variant == HoshiGlassVariant.surface || highContrast) {
      final fallbackFill = variant == HoshiGlassVariant.tinted
          ? (tintColor ?? pal.accent)
          : (tintColor ?? pal.surface);
      final borderColor = highContrast
          ? (pal.dark ? const Color(0x66FFFFFF) : const Color(0x4D000000))
          : (pal.dark ? const Color(0x1AFFFFFF) : const Color(0x10000000));
      return Container(
        padding: padding,
        decoration: ShapeDecoration(
          color: fallbackFill,
          shape: isCapsule
              ? StadiumBorder(
                  side: BorderSide(color: borderColor, width: highContrast ? 1.0 : 0.6),
                )
              : HoshiRadii.squircle(
                  radius,
                  side: BorderSide(color: borderColor, width: highContrast ? 1.0 : 0.6),
                ),
          shadows: elevatedShadow && !pal.dark
              ? const [
                  BoxShadow(
                    color: Color(0x0A000000),
                    blurRadius: 14,
                    offset: Offset(0, 4),
                  ),
                ]
              : null,
        ),
        child: child,
      );
    }

    final Color fill;
    switch (variant) {
      case HoshiGlassVariant.regular:
        fill = tintColor ?? pal.glassFill;
      case HoshiGlassVariant.controlTile:
        fill = tintColor ?? pal.glassControlTile;
      case HoshiGlassVariant.tinted:
        fill = (tintColor ?? pal.accent).withValues(alpha: pal.dark ? 0.90 : 0.94);
      case HoshiGlassVariant.droplet:
        fill = tintColor ??
            (pal.dark ? const Color(0x18FFFFFF) : const Color(0x2EFFFFFF));
      case HoshiGlassVariant.surface:
        fill = tintColor ?? pal.surface;
    }

    final shadows = elevatedShadow
        ? [
            BoxShadow(
              color: (variant == HoshiGlassVariant.tinted
                      ? (tintColor ?? pal.accent)
                      : const Color(0xFF000000))
                  .withValues(
                alpha: variant == HoshiGlassVariant.tinted
                    ? (pal.dark ? 0.36 : 0.24)
                    : (variant == HoshiGlassVariant.droplet
                        ? (pal.dark ? 0.45 : 0.16)
                        : (pal.dark ? 0.56 : 0.12)),
              ),
              blurRadius: variant == HoshiGlassVariant.droplet ? 24 : 26,
              spreadRadius: variant == HoshiGlassVariant.droplet ? 1 : -2,
              offset: Offset(0, variant == HoshiGlassVariant.droplet ? 6 : 10),
            ),
            if (!pal.dark && variant == HoshiGlassVariant.regular)
              const BoxShadow(
                color: Color(0x12000000),
                blurRadius: 3,
                offset: Offset(0, 1),
              ),
          ]
        : null;

    return DecoratedBox(
      decoration: ShapeDecoration(shape: shape, shadows: shadows),
      child: ClipPath(
        clipper: ShapeBorderClipper(shape: shape),
        child: BackdropFilter(
          filter: _buildFilter(effectiveR),
          child: CustomPaint(
            foregroundPainter: _OpticalGlassRimPainter(
              pal: pal,
              radius: radius,
              variant: variant,
            ),
            child: Container(
              padding: padding,
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                  colors: switch (variant) {
                    HoshiGlassVariant.tinted => [
                        Color.lerp(fill, const Color(0xFFFFFFFF), 0.14)!,
                        fill,
                        Color.lerp(fill, const Color(0xFF000000), 0.08)!,
                      ],
                    HoshiGlassVariant.droplet => pal.dark
                        ? const [
                            Color(0x28FFFFFF),
                            Color(0x0AFFFFFF),
                            Color(0x1CE8F4FF),
                          ]
                        : const [
                            Color(0x52FFFFFF),
                            Color(0x18FFFFFF),
                            Color(0x38FFFFFF),
                          ],
                    _ => [
                        Color.alphaBlend(
                          const Color(0xFFFFFFFF).withValues(alpha: pal.dark ? 0.09 : 0.36),
                          fill,
                        ),
                        fill,
                        Color.alphaBlend(
                          const Color(0xFFFFFFFF).withValues(alpha: pal.dark ? 0.03 : 0.14),
                          fill,
                        ),
                      ],
                  },
                  stops: const [0.0, 0.48, 1.0],
                ),
              ),
              child: child,
            ),
          ),
        ),
      ),
    );
  }
}

/// Paints the razor-sharp 45-degree top-left & bottom-right diagonal specular catchlight rim
/// visible across every floating glass pill, circle, and Control Center tile in iOS 26 frames 00:00..00:07.
class _OpticalGlassRimPainter extends CustomPainter {
  final HoshiPalette pal;
  final double radius;
  final HoshiGlassVariant variant;

  const _OpticalGlassRimPainter({
    required this.pal,
    required this.radius,
    required this.variant,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final rect = Offset.zero & size;
    final clampedR = radius >= 900
        ? math.min(size.width, size.height) / 2
        : math.min(radius, math.min(size.width, size.height) / 2);
    final isDroplet = variant == HoshiGlassVariant.droplet;
    final rrect = RRect.fromRectAndRadius(
      rect.deflate(isDroplet ? 0.8 : 0.55),
      Radius.circular(clampedR),
    );

    final Color brightTopLeft;
    final Color brightBottomRight;
    final Color midAccent;
    final Color darkEdge;

    if (isDroplet) {
      brightTopLeft = pal.dark ? const Color(0x66FFFFFF) : const Color(0xBAFFFFFF);
      brightBottomRight = pal.dark ? const Color(0x38FFFFFF) : const Color(0x88FFFFFF);
      midAccent = pal.prismCool.withValues(alpha: pal.dark ? 0.24 : 0.20);
      darkEdge = pal.dark ? const Color(0x10FFFFFF) : const Color(0x140A2244);
    } else if (pal.dark) {
      brightTopLeft = const Color(0x46FFFFFF);
      brightBottomRight = const Color(0x28FFFFFF);
      midAccent = const Color(0x14FFFFFF);
      darkEdge = const Color(0x0AFFFFFF);
    } else {
      brightTopLeft = const Color(0xC8FFFFFF);
      brightBottomRight = const Color(0x8AFFFFFF);
      midAccent = const Color(0x18000000);
      darkEdge = const Color(0x10000000);
    }

    final rimPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = isDroplet ? 0.9 : 0.75
      ..shader = SweepGradient(
        center: Alignment.center,
        colors: [
          midAccent,
          brightBottomRight, // bottom-right catchlight
          darkEdge,
          midAccent,
          brightTopLeft, // top-left primary catchlight
          brightTopLeft.withValues(alpha: isDroplet ? 0.45 : 0.35),
          midAccent,
        ],
        stops: const [0.0, 0.14, 0.34, 0.50, 0.62, 0.76, 1.0],
      ).createShader(rect);

    canvas.drawRRect(rrect, rimPaint);

    // Subtle crisp upper bevel glint
    final innerRect = RRect.fromRectAndRadius(
      rect.deflate(isDroplet ? 1.8 : 1.3),
      Radius.circular(math.max(0, clampedR - 1.2)),
    );
    final innerPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = isDroplet ? 0.75 : 0.55
      ..shader = LinearGradient(
        begin: Alignment.topCenter,
        end: Alignment.bottomCenter,
        colors: [
          const Color(0xFFFFFFFF).withValues(alpha: isDroplet ? 0.22 : (pal.dark ? 0.08 : 0.36)),
          const Color(0x00FFFFFF),
        ],
        stops: const [0.0, 0.38],
      ).createShader(rect);
    canvas.drawRRect(innerRect, innerPaint);
  }

  @override
  bool shouldRepaint(covariant _OpticalGlassRimPainter old) =>
      old.pal.dark != pal.dark || old.radius != radius || old.variant != variant;
}

/// Fused iOS 26 Top-Right Multi-Action Liquid Glass Pill (exact match for `≡  •••` in frame 00:00).
class HoshiGlassActionGroup extends StatelessWidget {
  final HoshiPalette pal;
  final List<HoshiGlassActionSpec> actions;
  final double height;

  const HoshiGlassActionGroup({
    super.key,
    required this.pal,
    required this.actions,
    this.height = 38,
  });

  @override
  Widget build(BuildContext context) {
    return HoshiLiquidGlass(
      pal: pal,
      radius: HoshiRadii.pill,
      blurSigma: 24,
      variant: HoshiGlassVariant.regular,
      padding: const EdgeInsets.symmetric(horizontal: 4),
      child: SizedBox(
        height: height,
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: actions.map((a) {
            return HoshiPressScale(
              pressedScale: 1.12,
              onTap: a.onTap,
              child: SizedBox(
                width: 38,
                height: height,
                child: Stack(
                  alignment: Alignment.center,
                  children: [
                    Icon(
                      a.icon,
                      size: a.iconSize,
                      color: a.color ?? pal.label,
                    ),
                    if (a.dotColor != null)
                      Positioned(
                        right: 6,
                        top: 7,
                        child: Container(
                          width: 7,
                          height: 7,
                          decoration: BoxDecoration(
                            color: a.dotColor,
                            shape: BoxShape.circle,
                            boxShadow: [
                              BoxShadow(
                                color: a.dotColor!.withValues(alpha: 0.6),
                                blurRadius: 5,
                              ),
                            ],
                          ),
                        ),
                      ),
                  ],
                ),
              ),
            );
          }).toList(),
        ),
      ),
    );
  }
}

class HoshiGlassActionSpec {
  final IconData icon;
  final VoidCallback? onTap;
  final Color? color;
  final Color? dotColor;
  final double iconSize;

  const HoshiGlassActionSpec({
    required this.icon,
    required this.onTap,
    this.color,
    this.dotColor,
    this.iconSize = 19,
  });
}

/// Iconic iOS 26 floating circular Liquid Glass button (top-right orb `君` in 00:01 & bottom-right circle in 00:00..00:06).
class HoshiGlassCircleButton extends StatelessWidget {
  final HoshiPalette pal;
  final IconData? icon;
  final String? text;
  final VoidCallback? onTap;
  final double size;
  final double iconSize;
  final Color? iconColor;
  final bool tinted;
  final int badge;

  const HoshiGlassCircleButton({
    super.key,
    required this.pal,
    this.icon,
    this.text,
    required this.onTap,
    this.size = 38,
    this.iconSize = 19,
    this.iconColor,
    this.tinted = false,
    this.badge = 0,
  });

  @override
  Widget build(BuildContext context) {
    final fg = iconColor ?? (tinted ? pal.onAccent : pal.label);
    return HoshiPressScale(
      pressedScale: 1.09,
      onTap: onTap,
      child: Stack(
        clipBehavior: Clip.none,
        children: [
          SizedBox(
            width: size,
            height: size,
            child: HoshiLiquidGlass(
              pal: pal,
              radius: HoshiRadii.pill,
              blurSigma: 24,
              variant: tinted ? HoshiGlassVariant.tinted : HoshiGlassVariant.regular,
              child: Center(
                child: text != null
                    ? Text(
                        text!,
                        style: HoshiType.callout(fg, weight: FontWeight.w600),
                      )
                    : Icon(icon, size: iconSize, color: fg),
              ),
            ),
          ),
          if (badge > 0)
            Positioned(
              right: -2,
              top: -2,
              child: Container(
                constraints: const BoxConstraints(minWidth: 18, minHeight: 18),
                padding: const EdgeInsets.symmetric(horizontal: 5),
                decoration: ShapeDecoration(
                  color: pal.red,
                  shape: const StadiumBorder(),
                ),
                alignment: Alignment.center,
                child: Text(
                  badge > 99 ? '99+' : '$badge',
                  style: HoshiType.caption2(
                    const Color(0xFFFFFFFF),
                    weight: FontWeight.w700,
                    tabular: true,
                  ).copyWith(fontSize: 10),
                ),
              ),
            ),
        ],
      ),
    );
  }
}

/// Floating iOS 26 Liquid Glass Capsule button for status & actions.
class HoshiGlassPillButton extends StatelessWidget {
  final HoshiPalette pal;
  final String label;
  final IconData? icon;
  final Color? dotColor;
  final Color? textColor;
  final VoidCallback? onTap;
  final bool tinted;

  const HoshiGlassPillButton({
    super.key,
    required this.pal,
    required this.label,
    this.icon,
    this.dotColor,
    this.textColor,
    this.onTap,
    this.tinted = false,
  });

  @override
  Widget build(BuildContext context) {
    final fg = textColor ?? (tinted ? pal.onAccent : pal.label);
    return HoshiPressScale(
      pressedScale: 1.05,
      onTap: onTap,
      child: HoshiLiquidGlass(
        pal: pal,
        radius: HoshiRadii.pill,
        blurSigma: 24,
        variant: tinted ? HoshiGlassVariant.tinted : HoshiGlassVariant.regular,
        padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 8),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (dotColor != null) ...[
              Container(
                width: 7,
                height: 7,
                decoration: BoxDecoration(
                  color: dotColor,
                  shape: BoxShape.circle,
                  boxShadow: [
                    BoxShadow(color: dotColor!.withValues(alpha: 0.60), blurRadius: 6),
                  ],
                ),
              ),
              const SizedBox(width: 6),
            ] else if (icon != null) ...[
              Icon(icon, size: 15, color: fg),
              const SizedBox(width: 5),
            ],
            Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: HoshiType.footnote(fg, weight: FontWeight.w600, tabular: true),
            ),
          ],
        ),
      ),
    );
  }
}

/// Exact iOS 26 Top Sliver Header (matches 00:00 `资料库`, 00:01 `主页`, 00:06 `广播`):
/// Bold 34pt Large Title flush left + floating Liquid Glass orb / fused pill flush right.
class HoshiGlassSliverHeader extends StatelessWidget {
  final HoshiPalette pal;
  final String title;
  final String? subtitle;
  final Widget? trailing;

  const HoshiGlassSliverHeader({
    super.key,
    required this.pal,
    required this.title,
    this.subtitle,
    this.trailing,
  });

  @override
  Widget build(BuildContext context) {
    final topPad = MediaQuery.of(context).padding.top;
    return SliverToBoxAdapter(
      child: Padding(
        padding: EdgeInsets.fromLTRB(20, topPad + 18, 18, 12),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    title,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: HoshiType.largeTitle(pal.label),
                  ),
                  if (subtitle != null && subtitle!.isNotEmpty) ...[
                    const SizedBox(height: 3),
                    Text(
                      subtitle!,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: HoshiType.footnote(pal.secondaryLabel, weight: FontWeight.w500),
                    ),
                  ],
                ],
              ),
            ),
            if (trailing != null) ...[
              const SizedBox(width: 12),
              trailing!,
            ],
          ],
        ),
      ),
    );
  }
}

/// Compact Apple HIG status pill with optional live breathing dot.
class HoshiStatusPill extends StatelessWidget {
  final String text;
  final Color color;
  final IconData? icon;
  final bool liveDot;
  final bool compact;

  const HoshiStatusPill({
    super.key,
    required this.text,
    required this.color,
    this.icon,
    this.liveDot = false,
    this.compact = false,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: EdgeInsets.symmetric(
        horizontal: compact ? 9 : 11,
        vertical: compact ? 3.5 : 5,
      ),
      decoration: ShapeDecoration(
        color: color.withValues(alpha: 0.16),
        shape: StadiumBorder(
          side: BorderSide(color: color.withValues(alpha: 0.28), width: 0.6),
        ),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (liveDot) ...[
            Container(
              width: 6.5,
              height: 6.5,
              decoration: BoxDecoration(color: color, shape: BoxShape.circle),
            ),
            const SizedBox(width: 5),
          ] else if (icon != null) ...[
            Icon(icon, size: compact ? 11.5 : 12.5, color: color),
            const SizedBox(width: 4),
          ],
          Flexible(
            child: Text(
              text,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: HoshiType.caption2(color, weight: FontWeight.w600, tabular: true)
                  .copyWith(fontSize: compact ? 11 : 11.5),
            ),
          ),
        ],
      ),
    );
  }
}

void triggerGlassHaptic() => HapticFeedback.lightImpact();
