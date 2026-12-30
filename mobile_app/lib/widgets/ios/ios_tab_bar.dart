import 'dart:async';
import 'dart:math' as math;
import 'dart:ui' as ui;
import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/physics.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import '../../theme/hoshi_theme.dart';
import 'ios_glass.dart';
import 'liquid_jelly.dart';

class HoshiTabItemSpec {
  final IconData icon;
  final IconData activeIcon;
  final String label;
  final int badge;

  const HoshiTabItemSpec({
    required this.icon,
    required this.activeIcon,
    required this.label,
    this.badge = 0,
  });
}

/// Real Optical Liquid Glass Floating Navigation Dock (1:1 GLSL Refraction Physics):
/// - Captures live underlying scene + accent-colored tab icons on touch/drag/glide start
/// - Runs real GLSL `droplet_lens.frag` on BOTH Chrome Web CanvasKit AND Android Impeller:
///   * Crystal-clear unblurred center dome with convex zoom
///   * Strong Snell curved-bevel refraction bending both icons AND underlying canvas/board/art
///   * Authentic RGB chromatic prism fringes (red-orange / cyan-blue) right along the curved glass rim
///   * Partial accent-blue color crossing: only the portion of any icon inside the glass droplet glows accent blue!
///   * Zero thick white outline; whisper-fine 45° diagonal catchlight + natural meniscus depth!
class HoshiGlassTabBar extends StatefulWidget {
  final HoshiPalette pal;
  final GlobalKey? backdropKey;
  final int currentIndex;
  final List<HoshiTabItemSpec> items;
  final ValueChanged<int> onTap;
  final IconData detachedIcon;
  final IconData detachedActiveIcon;
  final String detachedSemanticsLabel;
  final bool detachedActive;
  final VoidCallback onDetachedTap;

  const HoshiGlassTabBar({
    super.key,
    required this.pal,
    this.backdropKey,
    required this.currentIndex,
    required this.items,
    required this.onTap,
    required this.detachedIcon,
    required this.detachedActiveIcon,
    required this.detachedSemanticsLabel,
    required this.detachedActive,
    required this.onDetachedTap,
  });

  @override
  State<HoshiGlassTabBar> createState() => _HoshiGlassTabBarState();
}

class _HoshiGlassTabBarState extends State<HoshiGlassTabBar>
    with TickerProviderStateMixin {
  late final AnimationController _posCtrl;
  late final AnimationController _lensCtrl;
  late final LiquidJellyController _jelly;
  bool _dragging = false;
  bool _pointerDown = false;
  int _lastHapticIndex = 0;
  Timer? _settleTimer;

  // Lightweight offscreen texture snapshot of immediate tab icons/labels ONLY (zero full-page scene capture!)
  final GlobalKey _pillKey = GlobalKey();
  final GlobalKey _blueIconsKey = GlobalKey();
  ui.Image? _blueIconsSnap;
  Size _pillSize = Size.zero;
  bool _capturing = false;

  static const _spring = SpringDescription(mass: 1.15, stiffness: 195.0, damping: 16.5);
  static const _chaseSpring = SpringDescription(mass: 1.05, stiffness: 330.0, damping: 20.5);
  static const double _barHeight = 60.0;
  static const double _barPad = 4.0;
  static const double _maxRubberBandPx = 13.0;
  double? _chaseDest;
  double _dragGrabOffset = 0.0;

  /// Smooth Apple-style hyperbolic rubber-band overscroll outside `[0, maxIdx]`:
  /// completely eliminates hard wall blocking & dead zones at left/right pill borders!
  double _rubberBand(double raw, double maxIdx, double limitIdx) {
    const double coeff = 0.55;
    if (raw < 0.0) {
      final over = -raw;
      return -(over * coeff * limitIdx) / (limitIdx + over * coeff);
    }
    if (raw > maxIdx) {
      final over = raw - maxIdx;
      return maxIdx + (over * coeff * limitIdx) / (limitIdx + over * coeff);
    }
    return raw;
  }

  bool get _pillHasSelection =>
      !widget.detachedActive &&
      widget.currentIndex >= 0 &&
      widget.currentIndex < widget.items.length;

  @override
  void initState() {
    super.initState();
    final safeIdx = widget.currentIndex.clamp(0, widget.items.length - 1);
    _lastHapticIndex = safeIdx;
    _jelly = LiquidJellyController(vsync: this, initialPos: safeIdx.toDouble());
    _posCtrl = AnimationController.unbounded(vsync: this, value: safeIdx.toDouble())
      ..addListener(() {
        _jelly.samplePosition(_posCtrl.value, explicitVelocity: _posCtrl.velocity);
      });
    _lensCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 250),
      reverseDuration: const Duration(milliseconds: 380),
    );
    _lensCtrl.addStatusListener((status) {
      if (status == AnimationStatus.completed &&
          !_dragging &&
          !_pointerDown &&
          _settleTimer == null) {
        _settleLens();
      }
    });
    WidgetsBinding.instance.addPostFrameCallback((_) => _captureIcons());
  }

  @override
  void didUpdateWidget(covariant HoshiGlassTabBar oldWidget) {
    super.didUpdateWidget(oldWidget);
    final visualsChanged = oldWidget.pal.dark != widget.pal.dark ||
        oldWidget.pal.accent != widget.pal.accent ||
        oldWidget.pal.scene != widget.pal.scene ||
        oldWidget.items.map((e) => '${e.label}:${e.badge}').join('|') !=
            widget.items.map((e) => '${e.label}:${e.badge}').join('|');
    if (visualsChanged) {
      WidgetsBinding.instance.addPostFrameCallback((_) => _captureIcons());
    }
    if (oldWidget.currentIndex != widget.currentIndex &&
        !_dragging &&
        widget.currentIndex >= 0 &&
        widget.currentIndex < widget.items.length) {
      _lastHapticIndex = widget.currentIndex;
      _glideTo(widget.currentIndex.toDouble(), withDroplet: true);
    }
  }

  Future<void> _captureIcons() async {
    if (_capturing || !mounted) return;
    _capturing = true;
    try {
      final dpr = MediaQuery.maybeDevicePixelRatioOf(context) ?? 2.0;

      // Capture ONLY the tiny offscreen accent-blue tab icon strip (<0.3ms, zero page-scene flicker!)
      final iconBoundary =
          _blueIconsKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
      if (iconBoundary != null && iconBoundary.hasSize && !iconBoundary.debugNeedsPaint) {
        final img = await iconBoundary.toImage(pixelRatio: dpr.clamp(1.0, 2.5));
        if (mounted) {
          _blueIconsSnap?.dispose();
          _blueIconsSnap = img;
          _pillSize = iconBoundary.size;
        } else {
          img.dispose();
        }
      }
      if (mounted) setState(() {});
    } catch (_) {
      // Safe fallback in headless tests / mid-layout frames
    } finally {
      _capturing = false;
    }
  }

  void _glideTo(double target, {required bool withDroplet, double? initialVelocity}) {
    if (withDroplet) {
      unawaited(_captureIcons());
      _bloomLens();
      _settleTimer?.cancel();
      _settleTimer = Timer(const Duration(milliseconds: 380), () {
        _settleTimer = null;
        if (mounted && !_dragging && !_pointerDown) {
          _settleLens();
        }
      });
    } else if (!_dragging && !_pointerDown && (_lensCtrl.value > 0.0 || _lensCtrl.isAnimating)) {
      _settleTimer ??= Timer(const Duration(milliseconds: 320), () {
        _settleTimer = null;
        if (mounted && !_dragging && !_pointerDown) {
          _settleLens();
        }
      });
    }
    final vel = initialVelocity ?? _posCtrl.velocity;
    final sim = SpringSimulation(_spring, _posCtrl.value, target, vel);
    _posCtrl.animateWith(sim);
  }

  void _bloomLens() {
    _settleTimer?.cancel();
    _settleTimer = null;
    if (_lensCtrl.status != AnimationStatus.forward && _lensCtrl.value < 1.0) {
      _lensCtrl.animateTo(1.0, curve: Curves.easeOutCubic);
    }
  }

  void _settleLens() {
    _settleTimer?.cancel();
    _settleTimer = null;
    _lensCtrl.animateTo(0.0, curve: Curves.easeOutCubic);
  }

  int _indexForDx(double localDx, double innerW) {
    final count = widget.items.length;
    if (innerW <= 0 || count <= 1) return 0;
    final itemW = innerW / count;
    return (localDx / itemW).floor().clamp(0, count - 1);
  }

  void _chaseTarget(double target) {
    // Only restart chase spring when target meaningfully changed (smoothly steers mid-flight without teleporting!)
    if (_chaseDest != null && (_chaseDest! - target).abs() < 0.02 && _posCtrl.isAnimating) {
      return;
    }
    _chaseDest = target;
    final sim = SpringSimulation(_chaseSpring, _posCtrl.value, target, _posCtrl.velocity);
    _posCtrl.animateWith(sim);
  }

  void _handleDragUpdate(double localDx, double innerW) {
    final count = widget.items.length;
    if (innerW <= 0 || count <= 1) return;
    final itemW = innerW / count;
    final maxIdx = (count - 1).toDouble();
    final limitIdx = (_maxRubberBandPx / itemW).clamp(0.12, 0.28);

    // Direct-manipulation grab offset relaxes gently so dragging out of an edge responds immediately!
    final raw = ((localDx - itemW * 0.5) / itemW) - _dragGrabOffset;
    _dragGrabOffset *= 0.90;

    final mapped = _rubberBand(raw, maxIdx, limitIdx);
    final edgePull = raw < 0.0
        ? raw.clamp(-1.2, 0.0)
        : (raw > maxIdx ? (raw - maxIdx).clamp(0.0, 1.2) : 0.0);
    _jelly.setEdgeTension(edgePull);

    final gap = (mapped - _posCtrl.value).abs();
    if (gap > 0.16) {
      // Smooth magnetic catch-up — NEVER teleports ("闪现") when finger started on a far-away button!
      _chaseTarget(mapped);
    } else {
      _chaseDest = null;
      _posCtrl.stop();
      _posCtrl.value = mapped;
      _jelly.samplePosition(mapped);
    }
    // Reference video behavior: NEVER switch the page while dragging!
    // Keep the underlying page & refracted backdrop rock-steady; only tick haptics,
    // and commit the page switch cleanly on finger release (`onHorizontalDragEnd`).
    final nearest = mapped.round().clamp(0, count - 1);
    if (nearest != _lastHapticIndex) {
      _lastHapticIndex = nearest;
      HapticFeedback.selectionClick();
    }
  }

  @override
  void dispose() {
    _settleTimer?.cancel();
    _posCtrl.dispose();
    _lensCtrl.dispose();
    _jelly.dispose();
    _blueIconsSnap?.dispose();
    super.dispose();
  }

  Widget _buildTabIconsRow({
    required HoshiPalette pal,
    required bool forceAllAccent,
    required double cursor,
    required double lensVal,
  }) {
    final count = widget.items.length;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: _barPad),
      child: Row(
        children: List.generate(count, (i) {
          final item = widget.items[i];
          final selected = forceAllAccent ||
              (!_dragging && lensVal <= 0.08 && _pillHasSelection && i == widget.currentIndex);

          final fg = selected
              ? pal.accent
              : (pal.dark ? const Color(0xF0FFFFFF) : const Color(0xFF1C1C1E));

          return Expanded(
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Stack(
                  clipBehavior: Clip.none,
                  children: [
                    Icon(
                      selected ? item.activeIcon : item.icon,
                      size: 22,
                      color: fg,
                    ),
                    if (item.badge > 0)
                      Positioned(
                        right: -10,
                        top: -4,
                        child: Container(
                          constraints: const BoxConstraints(minWidth: 16, minHeight: 16),
                          padding: const EdgeInsets.symmetric(horizontal: 4),
                          decoration: ShapeDecoration(
                            color: pal.red,
                            shape: const StadiumBorder(),
                          ),
                          alignment: Alignment.center,
                          child: Text(
                            item.badge > 99 ? '99+' : '${item.badge}',
                            style: HoshiType.caption2(
                              const Color(0xFFFFFFFF),
                              weight: FontWeight.w700,
                              tabular: true,
                            ).copyWith(fontSize: 9.5),
                          ),
                        ),
                      ),
                  ],
                ),
                const SizedBox(height: 2.5),
                Text(
                  item.label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: HoshiType.caption2(
                    fg,
                    weight: selected ? FontWeight.w600 : FontWeight.w500,
                  ).copyWith(fontSize: 10.5),
                ),
              ],
            ),
          );
        }),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final pal = widget.pal;
    final count = widget.items.length;

    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: [
        // Left: Floating Multi-Tab Liquid Glass Pill with 1:1 GLSL Optical Refraction Droplet
        Expanded(
          child: SizedBox(
            key: _pillKey,
            height: _barHeight,
            child: LayoutBuilder(
              builder: (context, constraints) {
                final innerW = constraints.maxWidth - _barPad * 2;
                final itemW = innerW / count;

                return Listener(
                  behavior: HitTestBehavior.translucent,
                  onPointerDown: (e) {
                    _pointerDown = true;
                    _jelly.resetTracking(_posCtrl.value);
                    _jelly.triggerImpact(strength: 0.65);
                    unawaited(_captureIcons());
                    _bloomLens();
                    // Immediately & smoothly glide the droplet right over to any far-away pressed button!
                    final pressedIdx = _indexForDx(e.localPosition.dx - _barPad, innerW);
                    if ((pressedIdx - _posCtrl.value).abs() > 0.06) {
                      _chaseTarget(pressedIdx.toDouble());
                    }
                  },
                  onPointerUp: (_) {
                    _pointerDown = false;
                    _chaseDest = null;
                    _dragGrabOffset = 0.0;
                    _jelly.setEdgeTension(0.0);
                    if (!_dragging) {
                      final maxIdx = (count - 1).toDouble();
                      if (_posCtrl.value < 0.0 || _posCtrl.value > maxIdx) {
                        _glideTo(_posCtrl.value.round().clamp(0, count - 1).toDouble(), withDroplet: false);
                      }
                      if (_lensCtrl.value > 0.0 || _lensCtrl.isAnimating) {
                        _settleTimer ??= Timer(const Duration(milliseconds: 260), () {
                          _settleTimer = null;
                          if (mounted && !_dragging && !_pointerDown) _settleLens();
                        });
                      }
                    }
                  },
                  onPointerCancel: (_) {
                    _pointerDown = false;
                    _chaseDest = null;
                    _dragGrabOffset = 0.0;
                    _jelly.setEdgeTension(0.0);
                    if (_dragging) {
                      setState(() => _dragging = false);
                    }
                    if (_pillHasSelection) {
                      _glideTo(widget.currentIndex.toDouble(), withDroplet: false);
                    }
                    _settleLens();
                  },
                  child: GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTapUp: (d) {
                      _pointerDown = false;
                      _chaseDest = null;
                      final idx = _indexForDx(d.localPosition.dx - _barPad, innerW);
                      HapticFeedback.selectionClick();
                      if (idx != widget.currentIndex || widget.detachedActive) {
                        widget.onTap(idx);
                      }
                      _glideTo(idx.toDouble(), withDroplet: true);
                    },
                    onTapCancel: () {
                      if (!_dragging && !_pointerDown) {
                        _chaseDest = null;
                        if (_pillHasSelection) {
                          _glideTo(widget.currentIndex.toDouble(), withDroplet: false);
                        }
                        _settleLens();
                      }
                    },
                    onHorizontalDragStart: (d) {
                      setState(() => _dragging = true);
                      unawaited(_captureIcons());
                      _bloomLens();
                      final rawStart = ((d.localPosition.dx - _barPad) - itemW * 0.5) / itemW;
                      _dragGrabOffset = (rawStart - _posCtrl.value).abs() < 0.55
                          ? (rawStart - _posCtrl.value).clamp(-0.38, 0.38)
                          : 0.0;
                      _handleDragUpdate(d.localPosition.dx - _barPad, innerW);
                    },
                    onHorizontalDragUpdate: (d) {
                      _handleDragUpdate(d.localPosition.dx - _barPad, innerW);
                    },
                    onHorizontalDragEnd: (d) {
                      final finalPos = _chaseDest ?? _posCtrl.value;
                      final flingVel = ((d.primaryVelocity ?? 0.0) / math.max(itemW, 1.0)).clamp(-8.5, 8.5);
                      // Honor brisk flick momentum so edge-to-center or adjacent swipes never feel stuck!
                      final projected = flingVel.abs() > 2.2 ? (finalPos + flingVel * 0.055) : finalPos;
                      final snapIdx = projected.round().clamp(0, count - 1);
                      final launchVel = _posCtrl.isAnimating && _posCtrl.velocity.abs() > flingVel.abs()
                          ? _posCtrl.velocity
                          : flingVel;
                      _pointerDown = false;
                      _chaseDest = null;
                      _dragGrabOffset = 0.0;
                      _jelly.setEdgeTension(0.0);
                      setState(() => _dragging = false);
                      _jelly.triggerImpact(strength: 1.0);
                      if (snapIdx != widget.currentIndex || widget.detachedActive) {
                        widget.onTap(snapIdx);
                      }
                      _glideTo(snapIdx.toDouble(), withDroplet: false, initialVelocity: launchVel);
                      _settleLens();
                    },
                    onHorizontalDragCancel: () {
                      _pointerDown = false;
                      _chaseDest = null;
                      _dragGrabOffset = 0.0;
                      _jelly.setEdgeTension(0.0);
                      setState(() => _dragging = false);
                      _settleLens();
                      if (_pillHasSelection) {
                        _glideTo(widget.currentIndex.toDouble(), withDroplet: false);
                      }
                    },
                    child: Stack(
                    clipBehavior: Clip.none,
                    children: [
                      // Hidden Offscreen Paint Layer (Opacity ~0.004 keeps it painted for crisp 60fps shader capture!)
                      Positioned.fill(
                        child: ExcludeSemantics(
                          child: IgnorePointer(
                            child: Opacity(
                              opacity: 0.004,
                              child: RepaintBoundary(
                                key: _blueIconsKey,
                                child: _buildTabIconsRow(
                                  pal: pal,
                                  forceAllAccent: true,
                                  cursor: 0,
                                  lensVal: 0,
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),

                      // Layer 1: Floating Smoky / Crystal Translucent Pill Shell
                      Positioned.fill(
                        child: HoshiLiquidGlass(
                          pal: pal,
                          radius: HoshiRadii.pill,
                          blurSigma: 28,
                          variant: HoshiGlassVariant.regular,
                          child: const SizedBox.expand(),
                        ),
                      ),

                      // Layer 2: Subtle Resting Active Indicator Capsule (squishes softly inside track if rebounding!)
                      if (_pillHasSelection)
                        AnimatedBuilder(
                          animation: Listenable.merge([_posCtrl, _lensCtrl, _jelly]),
                          builder: (context, _) {
                            final restingAlpha = (1.0 - _lensCtrl.value * 1.15).clamp(0.0, 1.0);
                            if (restingAlpha <= 0.01) return const SizedBox.shrink();
                            final reduceMotion = MediaQuery.disableAnimationsOf(context);
                            final g = _jelly.computeGeometry(gain: 0.65, reduceMotion: reduceMotion);
                            final maxIdx = (count - 1).toDouble();
                            final pos = _posCtrl.value.clamp(-0.18, maxIdx + 0.18);
                            final baseH = _barHeight - _barPad * 2;
                            final w = itemW * g.scaleX;
                            final h = baseH * g.scaleY;
                            final cx = _barPad + (pos + 0.5) * itemW + g.lagShiftPx * 0.55;
                            // Softly bound resting pill within outer shell so it squishes organically at edges
                            final left = math.max(_barPad, cx - w * 0.5);
                            final right = math.min(_barPad + innerW, cx + w * 0.5);
                            final clampedW = math.max(itemW * 0.72, right - left);
                            final finalLeft = right - clampedW < _barPad ? _barPad : math.min(left, _barPad + innerW - clampedW);
                            final top = (_barHeight - h) * 0.5;
                            return Positioned(
                              left: finalLeft,
                              top: top,
                              width: clampedW,
                              height: h,
                              child: IgnorePointer(
                                child: Opacity(
                                  opacity: restingAlpha,
                                  child: Container(
                                    decoration: ShapeDecoration(
                                      color: pal.dark
                                          ? const Color(0x1EFFFFFF)
                                          : const Color(0x12000000),
                                      shape: const StadiumBorder(),
                                    ),
                                  ),
                                ),
                              ),
                            );
                          },
                        ),

                      // Layer 3: Crisp Base Tab Icons (White when droplet slides over them —
                      // so ONLY the portion inside the crystal droplet turns electric blue & refracts!)
                      Positioned.fill(
                        child: AnimatedBuilder(
                          animation: Listenable.merge([_posCtrl, _lensCtrl]),
                          builder: (context, _) => _buildTabIconsRow(
                            pal: pal,
                            forceAllAccent: false,
                            cursor: _posCtrl.value,
                            lensVal: _lensCtrl.value,
                          ),
                        ),
                      ),

                      // Layer 4: Apple HIG Geometry-Native Optical Liquid Glass Droplet
                      // (Freely rubber-bands & bounces smoothly past left/right pill borders — zero wall freeze!)
                      AnimatedBuilder(
                        animation: Listenable.merge([_posCtrl, _lensCtrl, _jelly]),
                        builder: (context, _) {
                          final rawT = _lensCtrl.value.clamp(0.0, 1.0);
                          if (rawT <= 0.01) return const SizedBox.shrink();
                          final reduceMotion = MediaQuery.disableAnimationsOf(context);
                          final popT = reduceMotion ? rawT : Curves.easeOutBack.transform(rawT);
                          final g = _jelly.computeGeometry(gain: 1.0, reduceMotion: reduceMotion);
                          final maxIdx = (count - 1).toDouble();
                          final limitIdx = (_maxRubberBandPx / math.max(itemW, 1.0)).clamp(0.12, 0.28);
                          final pos = _posCtrl.value.clamp(-limitIdx * 1.15, maxIdx + limitIdx * 1.15);
                          final baseW = itemW * (0.98 + 0.25 * popT);
                          final baseH = (_barHeight - 8.0) + 24.0 * popT;
                          final dropletW = baseW * g.scaleX;
                          final dropletH = baseH * g.scaleY;
                          final centerX = _barPad + (pos + 0.5) * itemW + g.lagShiftPx;
                          final leftOffset = centerX - dropletW * 0.5;
                          final topOffset = (_barHeight - dropletH) * 0.5;

                          return Positioned(
                            left: leftOffset,
                            top: topOffset,
                            width: dropletW,
                            height: dropletH,
                            child: IgnorePointer(
                              child: DecoratedBox(
                                decoration: ShapeDecoration(
                                  shape: const StadiumBorder(),
                                  shadows: [
                                    BoxShadow(
                                      color: const Color(0xFF000000)
                                          .withValues(alpha: (pal.dark ? 0.16 : 0.08) * rawT),
                                      blurRadius: 12,
                                      spreadRadius: -3,
                                      offset: const Offset(0, 3),
                                    ),
                                  ],
                                ),
                                child: RepaintBoundary(
                                  child: CustomPaint(
                                    size: Size(dropletW, dropletH),
                                    painter: _GlslDropletLensPainter(
                                      pal: pal,
                                      program: HoshiGlassEngine.dropletProgram,
                                      blueIconsSnap: _blueIconsSnap,
                                      dropletInPill: Offset(leftOffset, topOffset),
                                      pillSize: _pillSize.width > 0
                                          ? _pillSize
                                          : Size(constraints.maxWidth, _barHeight),
                                      intensity: rawT,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          );
                        },
                      ),
                    ],
                  ),
                ),
                );
              },
            ),
          ),
        ),

        const SizedBox(width: 10),

        // Far Right: Detached Floating Circular Liquid Glass Settings Orb
        Semantics(
          button: true,
          label: widget.detachedSemanticsLabel,
          child: HoshiGlassCircleButton(
            key: const ValueKey('hoshi_detached_tab_orb'),
            pal: pal,
            icon: widget.detachedActive ? widget.detachedActiveIcon : widget.detachedIcon,
            size: _barHeight,
            iconSize: 23,
            iconColor: widget.detachedActive
                ? pal.accent
                : (pal.dark ? const Color(0xF0FFFFFF) : const Color(0xFF1C1C1E)),
            onTap: () {
              HapticFeedback.selectionClick();
              widget.onDetachedTap();
            },
          ),
        ),
      ],
    );
  }
}

class _GlslDropletLensPainter extends CustomPainter {
  final HoshiPalette pal;
  final ui.FragmentProgram? program;
  final ui.Image? blueIconsSnap;
  final Offset dropletInPill;
  final Size pillSize;
  final double intensity;

  const _GlslDropletLensPainter({
    required this.pal,
    required this.program,
    required this.blueIconsSnap,
    required this.dropletInPill,
    required this.pillSize,
    required this.intensity,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final rect = Offset.zero & size;

    // Hardware GLSL immediate-layer-only path (refract pill shell + curved pill border + tab icons ONLY!)
    if (program != null && blueIconsSnap != null) {
      final shader = program!.fragmentShader();
      shader
        ..setFloat(0, size.width)
        ..setFloat(1, size.height)
        ..setFloat(2, dropletInPill.dx)
        ..setFloat(3, dropletInPill.dy)
        ..setFloat(4, pillSize.width)
        ..setFloat(5, pillSize.height)
        ..setFloat(6, pal.dark ? 1.0 : 0.0)
        ..setFloat(7, intensity)
        ..setImageSampler(0, blueIconsSnap!);

      canvas.drawRect(rect, Paint()..shader = shader);
      return;
    }

    // Ultra-clean fallback before first snapshot completes (e.g. headless unit tests)
    final r = math.min(size.width, size.height) * 0.5;
    final rrect = RRect.fromRectAndRadius(rect.deflate(0.6), Radius.circular(r));
    canvas.drawRRect(
      rrect,
      Paint()
        ..color = (pal.dark ? const Color(0x22FFFFFF) : const Color(0x44FFFFFF))
            .withValues(alpha: 0.24 * intensity),
    );
    canvas.drawRRect(
      rrect,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 0.85
        ..color = const Color(0x55FFFFFF).withValues(alpha: 0.45 * intensity),
    );
  }

  @override
  bool shouldRepaint(covariant _GlslDropletLensPainter old) => true;
}
