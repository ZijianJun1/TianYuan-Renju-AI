import 'dart:math' as math;
import 'dart:typed_data';
import 'package:cupertino_ui/cupertino_ui.dart';
import '../core/renju_models.dart';
import '../theme/hoshi_theme.dart';

/// Museum-grade 15x15 iOS 26 Touch Renju Board with:
/// - 4 calibrated materials (Kaya wood grain, Dark Walnut, Celadon Jade, Opal Graphite)
/// - Realistic 3D slate & clamshell stones with directional contact shadows & specular highlights
/// - iOS anti-misclick crosshair + pulsing ghost target stone
/// - Glowing crimson RIF 9.3 Forbidden X-Ray beams & floating badge
/// - AI Strategy Heatmap candidate bubbles + PV 1->2->3->4 ghost stones
/// - Luminous emerald 5-in-a-row win beam
class RenjuBoardWidget extends StatelessWidget {
  final HoshiPalette pal;
  final BoardMaterial material;
  final Uint8List grid;
  final List<MoveRecord> moves;
  final int viewStep;
  final int turn;
  final Uint8List forbiddenMap;
  final bool showMoveNums;
  final bool showForbidden;
  final bool showHeatmap;
  final bool renjuActive;
  final (int, int)? pendingCell;
  final ForbiddenDetail? forbiddenDetail;
  final List<CandidateMove> candidates;
  final CandidateMove? activeCandidate;
  final List<(int, int)> winLine;
  final void Function(int r, int c) onCellTap;

  const RenjuBoardWidget({
    super.key,
    required this.pal,
    required this.material,
    required this.grid,
    required this.moves,
    required this.viewStep,
    required this.turn,
    required this.forbiddenMap,
    required this.showMoveNums,
    required this.showForbidden,
    required this.showHeatmap,
    required this.renjuActive,
    required this.pendingCell,
    required this.forbiddenDetail,
    required this.candidates,
    required this.activeCandidate,
    required this.winLine,
    required this.onCellTap,
  });

  @override
  Widget build(BuildContext context) {
    return AspectRatio(
      aspectRatio: 1.0,
      child: LayoutBuilder(
        builder: (context, constraints) {
          final size = constraints.maxWidth;
          final pad = size * 0.056;
          final inner = size - pad * 2;
          final step = inner / (kBoardN - 1);

          return DecoratedBox(
            decoration: ShapeDecoration(
              shape: HoshiRadii.squircle(
                22,
                side: BorderSide(color: material.borderRim, width: 1.0),
              ),
              shadows: [
                BoxShadow(
                  color: const Color(0xFF000000).withValues(alpha: pal.dark ? 0.52 : 0.16),
                  blurRadius: 24,
                  offset: const Offset(0, 10),
                ),
              ],
            ),
            child: ClipPath(
              clipper: ShapeBorderClipper(shape: HoshiRadii.squircle(22)),
              child: GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTapUp: (details) {
                  final dx = details.localPosition.dx;
                  final dy = details.localPosition.dy;
                  final c = ((dx - pad) / step).round().clamp(0, kBoardN - 1);
                  final r = ((dy - pad) / step).round().clamp(0, kBoardN - 1);
                  final gx = pad + c * step;
                  final gy = pad + r * step;
                  if ((dx - gx).abs() <= step * 0.65 && (dy - gy).abs() <= step * 0.65) {
                    onCellTap(r, c);
                  }
                },
                child: Stack(
                  children: [
                    Positioned.fill(
                      child: CustomPaint(
                        painter: _RenjuBoardPainter(
                          pal: pal,
                          material: material,
                          grid: grid,
                          moves: moves,
                          viewStep: viewStep,
                          turn: turn,
                          forbiddenMap: forbiddenMap,
                          showMoveNums: showMoveNums,
                          showForbidden: showForbidden && renjuActive,
                          showHeatmap: showHeatmap,
                          pendingCell: pendingCell,
                          forbiddenDetail: forbiddenDetail,
                          candidates: candidates,
                          activeCandidate: activeCandidate,
                          winLine: winLine,
                        ),
                      ),
                    ),
                    // Floating Crimson Forbidden X-Ray Pill Badge
                    if (forbiddenDetail != null)
                      _buildFloatingBoardTag(
                        size: size,
                        pad: pad,
                        step: step,
                        r: forbiddenDetail!.r,
                        c: forbiddenDetail!.c,
                        text: forbiddenDetail!.title,
                        bg: const Color(0xE8D70015),
                        icon: CupertinoIcons.xmark_shield_fill,
                      ),
                    // Floating Candidate PV Telemetry Pill
                    if (showHeatmap && activeCandidate != null && forbiddenDetail == null)
                      _buildFloatingBoardTag(
                        size: size,
                        pad: pad,
                        step: step,
                        r: activeCandidate!.r,
                        c: activeCandidate!.c,
                        text:
                            '${coordToStr(activeCandidate!.r, activeCandidate!.c)} · 胜率 ${(activeCandidate!.winProb * 100).round()}% · 策略 ${(activeCandidate!.policyPrior * 100).round()}%',
                        bg: const Color(0xE6141822),
                        icon: CupertinoIcons.sparkles,
                        dotColor: const Color(0xFF30D158),
                      ),
                  ],
                ),
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildFloatingBoardTag({
    required double size,
    required double pad,
    required double step,
    required int r,
    required int c,
    required String text,
    required Color bg,
    required IconData icon,
    Color? dotColor,
  }) {
    final px = pad + c * step;
    final py = pad + r * step;
    final showBelow = r < 2;
    final top = (showBelow ? py + step * 0.72 : py - step * 1.68).clamp(8.0, size - 36.0);
    final left = (px - 96).clamp(8.0, size - 200.0);

    return Positioned(
      left: left,
      top: top,
      child: IgnorePointer(
        child: Container(
          constraints: const BoxConstraints(maxWidth: 196),
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
          decoration: ShapeDecoration(
            color: bg,
            shape: const StadiumBorder(
              side: BorderSide(color: Color(0x52FFFFFF), width: 0.8),
            ),
            shadows: const [
              BoxShadow(color: Color(0x66000000), blurRadius: 12, offset: Offset(0, 4)),
            ],
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              if (dotColor != null)
                Container(
                  width: 7,
                  height: 7,
                  margin: const EdgeInsets.only(right: 5),
                  decoration: BoxDecoration(color: dotColor, shape: BoxShape.circle),
                )
              else
                Padding(
                  padding: const EdgeInsets.only(right: 5),
                  child: Icon(icon, size: 12, color: const Color(0xFFFFFFFF)),
                ),
              Flexible(
                child: Text(
                  text,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: HoshiType.caption2(
                    const Color(0xFFFFFFFF),
                    weight: FontWeight.w600,
                    tabular: true,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _RenjuBoardPainter extends CustomPainter {
  final HoshiPalette pal;
  final BoardMaterial material;
  final Uint8List grid;
  final List<MoveRecord> moves;
  final int viewStep;
  final int turn;
  final Uint8List forbiddenMap;
  final bool showMoveNums;
  final bool showForbidden;
  final bool showHeatmap;
  final (int, int)? pendingCell;
  final ForbiddenDetail? forbiddenDetail;
  final List<CandidateMove> candidates;
  final CandidateMove? activeCandidate;
  final List<(int, int)> winLine;

  const _RenjuBoardPainter({
    required this.pal,
    required this.material,
    required this.grid,
    required this.moves,
    required this.viewStep,
    required this.turn,
    required this.forbiddenMap,
    required this.showMoveNums,
    required this.showForbidden,
    required this.showHeatmap,
    required this.pendingCell,
    required this.forbiddenDetail,
    required this.candidates,
    required this.activeCandidate,
    required this.winLine,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;
    final pad = w * 0.056;
    final inner = w - pad * 2;
    final step = inner / (kBoardN - 1);
    final stoneR = step * 0.455;

    // 1. Rich tactile board surface gradient + subtle wood grain streaks
    final bgRect = Offset.zero & size;
    canvas.drawRect(
      bgRect,
      Paint()
        ..shader = LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [material.bgTop, material.bgBottom],
        ).createShader(bgRect),
    );

    if (material == BoardMaterial.kaya || material == BoardMaterial.walnut) {
      final grainPaint = Paint()
        ..color = (material == BoardMaterial.kaya
            ? const Color(0x148B5A1B)
            : const Color(0x16241307))
        ..strokeWidth = 1.2;
      for (int i = 0; i < 24; i++) {
        final y = (i + 0.5) * (h / 24);
        canvas.drawLine(Offset(0, y), Offset(w, y + math.sin(i * 0.9) * 3.5), grainPaint);
      }
    }

    // Soft top-left studio lighting sheen
    canvas.drawRect(
      bgRect,
      Paint()
        ..shader = RadialGradient(
          center: const Alignment(-0.75, -0.75),
          radius: 1.15,
          colors: [
            const Color(0xFFFFFFFF).withValues(alpha: material == BoardMaterial.graphite ? 0.07 : 0.16),
            const Color(0x00FFFFFF),
          ],
        ).createShader(bgRect),
    );

    // 2. Crisp 15x15 Grid Lines & Outer Frame
    final gridPaint = Paint()
      ..color = material.lineColor
      ..strokeWidth = 0.85;
    final borderPaint = Paint()
      ..color = material.lineColor
      ..strokeWidth = 1.55
      ..style = PaintingStyle.stroke;

    for (int i = 0; i < kBoardN; i++) {
      final p = pad + i * step;
      canvas.drawLine(Offset(pad, p), Offset(w - pad, p), gridPaint);
      canvas.drawLine(Offset(p, pad), Offset(p, h - pad), gridPaint);
    }
    canvas.drawRect(Rect.fromLTWH(pad, pad, inner, inner), borderPaint);

    // 3. 5 Star Points (Tengen H8 + 4 corners)
    final starPaint = Paint()..color = material.lineColor;
    for (final (sr, sc) in const [(7, 7), (3, 3), (3, 11), (11, 3), (11, 11)]) {
      canvas.drawCircle(Offset(pad + sc * step, pad + sr * step), step * 0.135, starPaint);
    }

    // 4. Subtle Coordinates along edges (A..O & 15..1)
    final coordStyle = TextStyle(
      fontFamily: HoshiType.primaryFont,
      fontSize: math.max(7.5, step * 0.34),
      fontWeight: FontWeight.w600,
      color: material.coordColor,
    );
    for (int i = 0; i < kBoardN; i++) {
      final px = pad + i * step;
      _drawCenteredText(canvas, kColChars[i], Offset(px, pad * 0.42), coordStyle);
      _drawCenteredText(canvas, '${kBoardN - i}', Offset(pad * 0.44, pad + i * step), coordStyle);
    }

    // 5. Anti-Misclick Laser Crosshair + Ghost Target Stone
    if (pendingCell != null) {
      final (pr, pc) = pendingCell!;
      final cx = pad + pc * step;
      final cy = pad + pr * step;
      final crossPaint = Paint()
        ..color = pal.accent.withValues(alpha: 0.45)
        ..strokeWidth = 1.1;
      canvas.drawLine(Offset(pad, cy), Offset(w - pad, cy), crossPaint);
      canvas.drawLine(Offset(cx, pad), Offset(cx, h - pad), crossPaint);

      // Pulsing ring + translucent ghost stone
      canvas.drawCircle(
        Offset(cx, cy),
        stoneR * 1.15,
        Paint()
          ..color = pal.accent.withValues(alpha: 0.24)
          ..style = PaintingStyle.fill,
      );
      _drawStone(canvas, Offset(cx, cy), stoneR * 0.96, turn, ghostAlpha: 0.62);
      canvas.drawCircle(
        Offset(cx, cy),
        stoneR * 1.12,
        Paint()
          ..color = pal.accent
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.8,
      );
    }

    // 6. RIF 9.3 Forbidden Red X Marks (Black turn only)
    if (showForbidden && turn == kBlack) {
      final xPaint = Paint()
        ..color = const Color(0xE8FF3B30)
        ..strokeWidth = 1.9
        ..strokeCap = StrokeCap.round;
      final xGlow = Paint()
        ..color = const Color(0x36FF3B30)
        ..style = PaintingStyle.fill;
      final xr = step * 0.23;
      for (int pos = 0; pos < kBoardCells; pos++) {
        if (forbiddenMap[pos] > 0 && grid[pos] == kEmpty) {
          final r = pos ~/ kBoardN;
          final c = pos % kBoardN;
          final pt = Offset(pad + c * step, pad + r * step);
          canvas.drawCircle(pt, xr * 1.45, xGlow);
          canvas.drawLine(Offset(pt.dx - xr, pt.dy - xr), Offset(pt.dx + xr, pt.dy + xr), xPaint);
          canvas.drawLine(Offset(pt.dx + xr, pt.dy - xr), Offset(pt.dx - xr, pt.dy + xr), xPaint);
        }
      }
    }

    // 7. Build step-number lookup map up to viewStep
    final stepNumMap = <int, int>{};
    int lastPos = -1;
    final limit = math.min(viewStep, moves.length);
    for (int i = 0; i < limit; i++) {
      final m = moves[i];
      final pos = m.r * kBoardN + m.c;
      stepNumMap[pos] = i + 1;
      lastPos = pos;
    }

    // 8. Photorealistic 3D Slate & Clamshell Stones
    for (int pos = 0; pos < kBoardCells; pos++) {
      final v = grid[pos];
      if (v == kEmpty) continue;
      final r = pos ~/ kBoardN;
      final c = pos % kBoardN;
      final center = Offset(pad + c * step, pad + r * step);
      _drawStone(canvas, center, stoneR, v);

      final isLast = pos == lastPos;
      if (isLast) {
        canvas.drawCircle(
          center,
          stoneR * 0.84,
          Paint()
            ..color = v == kBlack ? const Color(0xFFF5A623) : const Color(0xFF0A84FF)
            ..style = PaintingStyle.stroke
            ..strokeWidth = 2.0,
        );
      }

      if (showMoveNums) {
        final sn = stepNumMap[pos];
        if (sn != null) {
          _drawCenteredText(
            canvas,
            '$sn',
            center,
            TextStyle(
              fontFamily: HoshiType.primaryFont,
              fontSize: sn >= 100 ? stoneR * 0.72 : stoneR * 0.88,
              fontWeight: FontWeight.w700,
              color: isLast
                  ? (v == kBlack ? const Color(0xFFFFD66B) : const Color(0xFF007AFF))
                  : (v == kBlack ? const Color(0xE8FFFFFF) : const Color(0xE81C1C1E)),
            ),
          );
        }
      }
    }

    // 9. AI Strategy Heatmap Candidate Bubbles + PV 1..4 Ghost Stones
    if (showHeatmap && candidates.isNotEmpty) {
      for (int i = 0; i < candidates.length; i++) {
        final cand = candidates[i];
        if (grid[cand.r * kBoardN + cand.c] != kEmpty) continue;
        final pt = Offset(pad + cand.c * step, pad + cand.r * step);
        final isBest = i == 0;
        final isSel = activeCandidate == cand;
        final ringCol = isBest ? const Color(0xFF30D158) : const Color(0xFF0A84FF);
        canvas.drawCircle(
          pt,
          stoneR * (isSel ? 1.04 : 0.94),
          Paint()..color = ringCol.withValues(alpha: isSel ? 0.36 : 0.22),
        );
        canvas.drawCircle(
          pt,
          stoneR * (isSel ? 1.04 : 0.94),
          Paint()
            ..color = ringCol
            ..style = PaintingStyle.stroke
            ..strokeWidth = isBest || isSel ? 2.1 : 1.4,
        );
        _drawCenteredText(
          canvas,
          '${(cand.winProb * 100).round()}%',
          pt,
          TextStyle(
            fontFamily: HoshiType.primaryFont,
            fontSize: stoneR * 0.68,
            fontWeight: FontWeight.w700,
            color: material == BoardMaterial.graphite ? const Color(0xFFFFFFFF) : const Color(0xFF0A1426),
          ),
        );
      }

      // Draw PV 1..4 Ghost Sequence for active candidate
      if (activeCandidate != null && activeCandidate!.pv.length > 1) {
        for (int k = 1; k < math.min(5, activeCandidate!.pv.length); k++) {
          final (pr, pc) = activeCandidate!.pv[k];
          if (grid[pr * kBoardN + pc] != kEmpty) continue;
          final pt = Offset(pad + pc * step, pad + pr * step);
          final pvColor = (k % 2 == 0) ? turn : (turn == kBlack ? kWhite : kBlack);
          _drawStone(canvas, pt, stoneR * 0.84, pvColor, ghostAlpha: 0.45);
          _drawCenteredText(
            canvas,
            '${k + 1}',
            pt,
            TextStyle(
              fontFamily: HoshiType.primaryFont,
              fontSize: stoneR * 0.78,
              fontWeight: FontWeight.w700,
              color: pvColor == kBlack ? const Color(0xFFFFFFFF) : const Color(0xFF1C1C1E),
            ),
          );
        }
      }
    }

    // 10. RIF 9.3 Crimson Forbidden X-Ray Threat Beams!
    if (forbiddenDetail != null) {
      final fpt = Offset(pad + forbiddenDetail!.c * step, pad + forbiddenDetail!.r * step);
      final glowBeam = Paint()
        ..color = const Color(0x55FF3B30)
        ..strokeWidth = step * 0.34
        ..strokeCap = StrokeCap.round
        ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 5);
      final coreBeam = Paint()
        ..color = const Color(0xF5FF3B30)
        ..strokeWidth = step * 0.13
        ..strokeCap = StrokeCap.round;
      for (final seg in forbiddenDetail!.segments) {
        final p1 = Offset(pad + seg.c1 * step, pad + seg.r1 * step);
        final p2 = Offset(pad + seg.c2 * step, pad + seg.r2 * step);
        canvas.drawLine(p1, p2, glowBeam);
        canvas.drawLine(p1, p2, coreBeam);
      }
      canvas.drawCircle(
        fpt,
        stoneR * 1.02,
        Paint()
          ..color = const Color(0x44FF3B30)
          ..style = PaintingStyle.fill,
      );
      canvas.drawCircle(
        fpt,
        stoneR * 1.02,
        Paint()
          ..color = const Color(0xFFFF453A)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2.0,
      );
    }

    // 11. Luminous Emerald 5-in-a-Row Win Beam!
    if (winLine.length >= 2) {
      final p1 = Offset(pad + winLine.first.$2 * step, pad + winLine.first.$1 * step);
      final p2 = Offset(pad + winLine.last.$2 * step, pad + winLine.last.$1 * step);
      canvas.drawLine(
        p1,
        p2,
        Paint()
          ..color = const Color(0x7030D158)
          ..strokeWidth = step * 0.38
          ..strokeCap = StrokeCap.round
          ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 7),
      );
      canvas.drawLine(
        p1,
        p2,
        Paint()
          ..color = const Color(0xFF4FFFA1)
          ..strokeWidth = step * 0.14
          ..strokeCap = StrokeCap.round,
      );
    }
  }

  void _drawStone(Canvas canvas, Offset center, double r, int color, {double ghostAlpha = 1.0}) {
    if (ghostAlpha >= 0.99) {
      canvas.drawCircle(
        center + Offset(r * 0.14, r * 0.18),
        r * 1.02,
        Paint()
          ..color = const Color(0x52000000)
          ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 3.2),
      );
    }

    final rect = Rect.fromCircle(center: center, radius: r);
    final shader = color == kBlack
        ? RadialGradient(
            center: const Alignment(-0.35, -0.38),
            radius: 0.95,
            colors: [
              const Color(0xFF565B66).withValues(alpha: ghostAlpha),
              const Color(0xFF1D2026).withValues(alpha: ghostAlpha),
              const Color(0xFF0A0B0F).withValues(alpha: ghostAlpha),
            ],
            stops: const [0.0, 0.45, 1.0],
          ).createShader(rect)
        : RadialGradient(
            center: const Alignment(-0.32, -0.36),
            radius: 0.95,
            colors: [
              const Color(0xFFFFFFFF).withValues(alpha: ghostAlpha),
              const Color(0xFFF0F1F5).withValues(alpha: ghostAlpha),
              const Color(0xFFC9CCD6).withValues(alpha: ghostAlpha),
            ],
            stops: const [0.0, 0.58, 1.0],
          ).createShader(rect);

    canvas.drawCircle(center, r, Paint()..shader = shader);
    canvas.drawCircle(
      center,
      r - 0.4,
      Paint()
        ..color = (color == kBlack ? const Color(0x28FFFFFF) : const Color(0x36000000))
            .withValues(alpha: ghostAlpha * 0.35)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 0.7,
    );
  }

  void _drawCenteredText(Canvas canvas, String text, Offset center, TextStyle style) {
    final tp = TextPainter(
      text: TextSpan(text: text, style: style),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, center - Offset(tp.width / 2, tp.height / 2));
  }

  @override
  bool shouldRepaint(covariant _RenjuBoardPainter old) => true;
}

/// Crisp 5x5 Mini Opening Board painted inside every RIF 26 Opening card!
class MiniOpeningBoard extends StatelessWidget {
  final RifOpening opening;
  final double size;

  const MiniOpeningBoard({super.key, required this.opening, this.size = 54});

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: size,
      height: size,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(10),
        child: CustomPaint(painter: _MiniOpeningPainter(opening)),
      ),
    );
  }
}

class _MiniOpeningPainter extends CustomPainter {
  final RifOpening op;
  const _MiniOpeningPainter(this.op);

  @override
  void paint(Canvas canvas, Size size) {
    final rect = Offset.zero & size;
    canvas.drawRect(
      rect,
      Paint()
        ..shader = const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Color(0xFFE7BD6F), Color(0xFFD5A04C)],
        ).createShader(rect),
    );
    final pad = size.width * 0.14;
    final step = (size.width - pad * 2) / 4;
    final gp = Paint()
      ..color = const Color(0x993B2610)
      ..strokeWidth = 0.7;
    for (int i = 0; i < 5; i++) {
      final p = pad + i * step;
      canvas.drawLine(Offset(pad, p), Offset(size.width - pad, p), gp);
      canvas.drawLine(Offset(p, pad), Offset(p, size.height - pad), gp);
    }
    final r = step * 0.42;
    void stone(int dx, int dy, bool blk, String num) {
      final pt = Offset(pad + (2 + dx) * step, pad + (2 - dy) * step);
      canvas.drawCircle(pt, r, Paint()..color = blk ? const Color(0xFF14161A) : const Color(0xFFFAFAFC));
      canvas.drawCircle(
        pt,
        r,
        Paint()
          ..color = blk ? const Color(0x44FFFFFF) : const Color(0x44000000)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 0.6,
      );
      final tp = TextPainter(
        text: TextSpan(
          text: num,
          style: TextStyle(
            fontSize: r * 1.15,
            fontWeight: FontWeight.w700,
            color: blk ? const Color(0xFFFFFFFF) : const Color(0xFF1C1C1E),
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      tp.paint(canvas, pt - Offset(tp.width / 2, tp.height / 2));
    }

    stone(0, 0, true, '1');
    stone(op.w2Offset.$1, op.w2Offset.$2, false, '2');
    stone(op.b3Offset.$1, op.b3Offset.$2, true, '3');
  }

  @override
  bool shouldRepaint(covariant _MiniOpeningPainter old) => old.op.code != op.code;
}
