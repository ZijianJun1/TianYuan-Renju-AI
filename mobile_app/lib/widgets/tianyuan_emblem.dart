import 'dart:math' as math;
import 'package:cupertino_ui/cupertino_ui.dart';
import '../theme/hoshi_theme.dart';

/// Bespoke Obsidian & Champagne-Gold Renju App Emblem:
/// Deep satin obsidian squircle + etched champagne-gold 3×3 Renju star-point grid
/// + luminous central 天元 point + sculpted 3D glossy black obsidian & pearl ivory stones.
class TianYuanEmblem extends StatelessWidget {
  final double size;
  final double? cornerRadius;
  final bool elevated;

  const TianYuanEmblem({
    super.key,
    this.size = 38,
    this.cornerRadius,
    this.elevated = true,
  });

  @override
  Widget build(BuildContext context) {
    final radius = cornerRadius ?? (size * 0.25);
    return Container(
      width: size,
      height: size,
      decoration: ShapeDecoration(
        shape: HoshiRadii.squircle(radius),
        shadows: elevated
            ? [
                BoxShadow(
                  color: const Color(0xFF000000).withValues(alpha: 0.36),
                  blurRadius: size * 0.28,
                  offset: Offset(0, size * 0.10),
                ),
                BoxShadow(
                  color: const Color(0xFFD8A84E).withValues(alpha: 0.18),
                  blurRadius: size * 0.34,
                  spreadRadius: -2,
                ),
              ]
            : null,
      ),
      child: ClipPath(
        clipper: ShapeBorderClipper(shape: HoshiRadii.squircle(radius)),
        child: CustomPaint(
          size: Size.square(size),
          painter: _TianYuanEmblemPainter(),
        ),
      ),
    );
  }
}

class _TianYuanEmblemPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;
    final rect = Offset.zero & size;

    // 1. Deep obsidian satin lacquer background
    canvas.drawRect(
      rect,
      Paint()
        ..shader = const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Color(0xFF282B36), Color(0xFF13151C), Color(0xFF0A0B0F)],
          stops: [0.0, 0.55, 1.0],
        ).createShader(rect),
    );

    // 2. Warm champagne-gold ambient radial glow at center
    final center = Offset(w * 0.5, h * 0.5);
    canvas.drawCircle(
      center,
      w * 0.52,
      Paint()
        ..shader = const RadialGradient(
          colors: [Color(0x3CF4C668), Color(0x12D49B38), Color(0x00000000)],
          stops: [0.0, 0.48, 1.0],
        ).createShader(Rect.fromCircle(center: center, radius: w * 0.52)),
    );

    // 3. Delicate etched champagne-gold 3×3 Renju star-point grid
    final gridPaint = Paint()
      ..shader = const RadialGradient(
        colors: [Color(0x9AEBC374), Color(0x28D49F45), Color(0x00D49F45)],
        stops: [0.0, 0.65, 1.0],
      ).createShader(Rect.fromCircle(center: center, radius: w * 0.46))
      ..strokeWidth = math.max(0.7, w * 0.024)
      ..strokeCap = StrokeCap.round;

    final margin = w * 0.16;
    final step = (w - margin * 2) / 2.0;
    for (int i = 0; i < 3; i++) {
      final pos = margin + i * step;
      canvas.drawLine(Offset(pos, margin * 0.65), Offset(pos, h - margin * 0.65), gridPaint);
      canvas.drawLine(Offset(margin * 0.65, pos), Offset(w - margin * 0.65, pos), gridPaint);
    }

    // 4. Luminous golden 天元 (Tengen) star point right at center
    canvas.drawCircle(
      center,
      w * 0.072,
      Paint()..color = const Color(0x45F6C76B),
    );
    canvas.drawCircle(
      center,
      w * 0.042,
      Paint()..color = const Color(0xFFF6CB72),
    );

    // 5. Sculpted 3D Pearl Ivory White Stone (top-right quadrant)
    final stoneR = w * 0.188;
    final wPos = Offset(w * 0.65, h * 0.35);
    canvas.drawCircle(
      wPos.translate(w * 0.015, h * 0.032),
      stoneR * 1.04,
      Paint()
        ..color = const Color(0x66000000)
        ..maskFilter = MaskFilter.blur(BlurStyle.normal, w * 0.05),
    );
    canvas.drawCircle(
      wPos,
      stoneR,
      Paint()
        ..shader = RadialGradient(
          center: const Alignment(-0.35, -0.38),
          radius: 1.05,
          colors: const [Color(0xFFFFFFFF), Color(0xFFE7EAF2), Color(0xFFB5BCCB)],
          stops: const [0.0, 0.58, 1.0],
        ).createShader(Rect.fromCircle(center: wPos, radius: stoneR)),
    );

    // 6. Sculpted 3D Glossy Obsidian Black Stone (bottom-left quadrant) with warm gold rim kiss
    final bPos = Offset(w * 0.35, h * 0.65);
    canvas.drawCircle(
      bPos.translate(w * 0.015, h * 0.035),
      stoneR * 1.06,
      Paint()
        ..color = const Color(0x88000000)
        ..maskFilter = MaskFilter.blur(BlurStyle.normal, w * 0.055),
    );
    canvas.drawCircle(
      bPos,
      stoneR,
      Paint()
        ..shader = RadialGradient(
          center: const Alignment(-0.34, -0.38),
          radius: 1.05,
          colors: const [Color(0xFF5D6373), Color(0xFF1A1D25), Color(0xFF050608)],
          stops: const [0.0, 0.54, 1.0],
        ).createShader(Rect.fromCircle(center: bPos, radius: stoneR)),
    );
    // Crisp specular crescent on black stone
    canvas.drawCircle(
      bPos.translate(-stoneR * 0.30, -stoneR * 0.32),
      stoneR * 0.24,
      Paint()
        ..shader = const RadialGradient(
          colors: [Color(0x99FFFFFF), Color(0x00FFFFFF)],
        ).createShader(
          Rect.fromCircle(
            center: bPos.translate(-stoneR * 0.30, -stoneR * 0.32),
            radius: stoneR * 0.24,
          ),
        ),
    );
    // Warm champagne gold rim highlight on black stone
    canvas.drawCircle(
      bPos,
      stoneR - math.max(0.5, w * 0.014),
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = math.max(0.6, w * 0.022)
        ..shader = const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Color(0x66F6CC78), Color(0x00FFFFFF), Color(0x38F0BE62)],
        ).createShader(Rect.fromCircle(center: bPos, radius: stoneR)),
    );

    // 7. Subtle Apple studio top-edge glass sheen + hairline inner border
    final topGloss = Rect.fromLTWH(0, 0, w, h * 0.42);
    canvas.drawRect(
      topGloss,
      Paint()
        ..shader = const LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [Color(0x22FFFFFF), Color(0x00FFFFFF)],
        ).createShader(topGloss),
    );
    final rimR = w * 0.24;
    canvas.drawRRect(
      RRect.fromRectAndRadius(rect.deflate(math.max(0.5, w * 0.015)), Radius.circular(rimR)),
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = math.max(0.7, w * 0.022)
        ..shader = const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Color(0x66F5D28B), Color(0x16FFFFFF), Color(0x3CE0B158)],
        ).createShader(rect),
    );
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}
