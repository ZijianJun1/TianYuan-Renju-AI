import 'dart:async';
import 'dart:math' as math;
import 'dart:ui' as ui;
import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/physics.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import '../../theme/hoshi_theme.dart';
import 'ios_glass.dart';
import 'ios_press_scale.dart';
import 'liquid_jelly.dart';

/// Real iOS 26 Editorial Bold Section Title with optional inline `>` chevron
/// (matches `专属精选推荐`, `最近播放 >`, `最近添加`, `新近内容 >` in frames 00:00, 00:01, 00:06).
class HoshiEditorialHeader extends StatelessWidget {
  final HoshiPalette pal;
  final String title;
  final String? trailingText;
  final VoidCallback? onTap;
  final EdgeInsetsGeometry padding;

  const HoshiEditorialHeader({
    super.key,
    required this.pal,
    required this.title,
    this.trailingText,
    this.onTap,
    this.padding = const EdgeInsets.fromLTRB(20, 22, 16, 10),
  });

  @override
  Widget build(BuildContext context) {
    final row = Row(
      children: [
        Flexible(
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Flexible(
                child: Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: HoshiType.title2(pal.label),
                ),
              ),
              if (onTap != null) ...[
                const SizedBox(width: 4),
                Icon(
                  CupertinoIcons.chevron_right,
                  size: 18,
                  color: pal.secondaryLabel,
                ),
              ],
            ],
          ),
        ),
        if (trailingText != null && trailingText!.isNotEmpty) ...[
          const Spacer(),
          Text(
            trailingText!,
            style: HoshiType.footnote(pal.accent, weight: FontWeight.w600),
          ),
        ],
      ],
    );

    return Padding(
      padding: padding,
      child: onTap == null
          ? row
          : GestureDetector(
              behavior: HitTestBehavior.opaque,
              onTap: () {
                HapticFeedback.selectionClick();
                onTap!();
              },
              child: row,
            ),
    );
  }
}

/// Real iOS 26 Frameless Edge-to-Edge List sitting directly on `#000000` / `#FFFFFF` canvas
/// (exact match for `播放列表 / 艺人 / 专辑 / 歌曲 / 已下载` in frame 00:00 — NO boxy card wrapper!).
class HoshiFlatListSection extends StatelessWidget {
  final HoshiPalette pal;
  final List<Widget> children;
  final double dividerIndent;
  final bool topHairline;

  const HoshiFlatListSection({
    super.key,
    required this.pal,
    required this.children,
    this.dividerIndent = 58,
    this.topHairline = false,
  });

  @override
  Widget build(BuildContext context) {
    final items = <Widget>[];
    if (topHairline && children.isNotEmpty) {
      items.add(
        Padding(
          padding: EdgeInsets.only(left: dividerIndent),
          child: Container(height: 0.5, color: pal.separator),
        ),
      );
    }
    for (var i = 0; i < children.length; i++) {
      items.add(children[i]);
      items.add(
        Padding(
          padding: EdgeInsets.only(left: dividerIndent),
          child: Container(height: 0.5, color: pal.separator),
        ),
      );
    }
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: items,
    );
  }
}

/// Frameless Apple Music / Files Row (frame 00:00):
/// Crisp monochrome 22pt SF icon (or custom leading) + 17pt label + subtle count/badge + `>` chevron.
class HoshiFlatRow extends StatefulWidget {
  final HoshiPalette pal;
  final IconData? icon;
  final Color? iconColor;
  final Widget? leading;
  final String title;
  final String? subtitle;
  final String? value;
  final Widget? trailing;
  final bool selected;
  final bool showChevron;
  final VoidCallback? onTap;
  final VoidCallback? onLongPress;

  const HoshiFlatRow({
    super.key,
    required this.pal,
    this.icon,
    this.iconColor,
    this.leading,
    required this.title,
    this.subtitle,
    this.value,
    this.trailing,
    this.selected = false,
    this.showChevron = true,
    this.onTap,
    this.onLongPress,
  });

  @override
  State<HoshiFlatRow> createState() => _HoshiFlatRowState();
}

class _HoshiFlatRowState extends State<HoshiFlatRow> {
  bool _pressed = false;

  @override
  Widget build(BuildContext context) {
    final pal = widget.pal;
    final interactive = widget.onTap != null || widget.onLongPress != null;
    final fgIcon = widget.iconColor ?? (widget.selected ? pal.accent : pal.label);

    final row = AnimatedContainer(
      duration: const Duration(milliseconds: 85),
      color: _pressed ? pal.pressHighlight : const Color(0x00000000),
      padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 13),
      constraints: const BoxConstraints(minHeight: 52),
      child: Row(
        children: [
          if (widget.leading != null) ...[
            widget.leading!,
            const SizedBox(width: 14),
          ] else if (widget.icon != null) ...[
            SizedBox(
              width: 26,
              child: Icon(widget.icon, size: 22, color: fgIcon),
            ),
            const SizedBox(width: 12),
          ],
          Expanded(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  widget.title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: HoshiType.body(
                    widget.selected ? pal.accent : pal.label,
                    weight: widget.selected ? FontWeight.w600 : FontWeight.w400,
                  ),
                ),
                if (widget.subtitle != null && widget.subtitle!.isNotEmpty) ...[
                  const SizedBox(height: 2),
                  Text(
                    widget.subtitle!,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: HoshiType.footnote(pal.secondaryLabel),
                  ),
                ],
              ],
            ),
          ),
          if (widget.value != null && widget.value!.isNotEmpty) ...[
            const SizedBox(width: 8),
            Text(
              widget.value!,
              style: HoshiType.callout(pal.secondaryLabel, tabular: true),
            ),
          ],
          if (widget.trailing != null) ...[
            const SizedBox(width: 8),
            widget.trailing!,
          ],
          if (widget.showChevron) ...[
            const SizedBox(width: 8),
            Icon(CupertinoIcons.chevron_right, size: 15, color: pal.tertiaryLabel),
          ],
        ],
      ),
    );

    if (!interactive) return row;
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTapDown: (_) => setState(() => _pressed = true),
      onTapUp: (_) => setState(() => _pressed = false),
      onTapCancel: () => setState(() => _pressed = false),
      onTap: widget.onTap == null
          ? null
          : () {
              HapticFeedback.selectionClick();
              widget.onTap!();
            },
      onLongPress: widget.onLongPress == null
          ? null
          : () {
              HapticFeedback.mediumImpact();
              widget.onLongPress!();
            },
      child: row,
    );
  }
}

/// Standard iOS 26 grouped-form section header (13pt Semibold secondary label).
class HoshiSectionHeader extends StatelessWidget {
  final HoshiPalette pal;
  final String title;
  final String? actionLabel;
  final VoidCallback? onAction;
  final EdgeInsetsGeometry padding;

  const HoshiSectionHeader({
    super.key,
    required this.pal,
    required this.title,
    this.actionLabel,
    this.onAction,
    this.padding = const EdgeInsets.fromLTRB(26, 20, 18, 8),
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: padding,
      child: Row(
        children: [
          Expanded(
            child: Text(
              title,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: HoshiType.footnote(pal.secondaryLabel, weight: FontWeight.w600),
            ),
          ),
          if (actionLabel != null && onAction != null)
            CupertinoButton(
              padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
              minimumSize: Size.zero,
              onPressed: () {
                HapticFeedback.selectionClick();
                onAction!();
              },
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(actionLabel!, style: HoshiType.footnote(pal.accent, weight: FontWeight.w600)),
                  const SizedBox(width: 2),
                  Icon(CupertinoIcons.chevron_right, size: 12, color: pal.accent),
                ],
              ),
            ),
        ],
      ),
    );
  }
}

/// Standard iOS footnote under a grouped section.
class HoshiSectionFooter extends StatelessWidget {
  final HoshiPalette pal;
  final String text;
  final EdgeInsetsGeometry padding;

  const HoshiSectionFooter({
    super.key,
    required this.pal,
    required this.text,
    this.padding = const EdgeInsets.fromLTRB(26, 8, 22, 0),
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: padding,
      child: Text(
        text,
        style: HoshiType.caption1(pal.tertiaryLabel, weight: FontWeight.w400),
      ),
    );
  }
}

/// Crisp iOS 26 Inset Grouped Container (used for Settings, Forms & Sheets).
class HoshiInsetGroup extends StatelessWidget {
  final HoshiPalette pal;
  final List<Widget> children;
  final double dividerIndent;
  final EdgeInsetsGeometry margin;
  final EdgeInsetsGeometry? padding;
  final double radius;

  const HoshiInsetGroup({
    super.key,
    required this.pal,
    required this.children,
    this.dividerIndent = 58,
    this.margin = const EdgeInsets.symmetric(horizontal: 16),
    this.padding,
    this.radius = HoshiRadii.group,
  });

  @override
  Widget build(BuildContext context) {
    final items = <Widget>[];
    for (var i = 0; i < children.length; i++) {
      items.add(children[i]);
      if (i < children.length - 1) {
        items.add(
          Padding(
            padding: EdgeInsets.only(left: dividerIndent),
            child: Container(height: 0.5, color: pal.separator),
          ),
        );
      }
    }

    return Padding(
      padding: margin,
      child: DecoratedBox(
        decoration: ShapeDecoration(
          color: pal.dark ? pal.surface : pal.surfaceElevated,
          shape: HoshiRadii.squircle(
            radius,
            side: BorderSide(
              color: pal.dark ? const Color(0x1CFFFFFF) : const Color(0x14000000),
              width: 0.6,
            ),
          ),
          shadows: pal.dark
              ? null
              : const [
                  BoxShadow(
                    color: Color(0x09000000),
                    blurRadius: 12,
                    offset: Offset(0, 3),
                  ),
                ],
        ),
        child: ClipPath(
          clipper: ShapeBorderClipper(shape: HoshiRadii.squircle(radius)),
          child: Padding(
            padding: padding ?? EdgeInsets.zero,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: items,
            ),
          ),
        ),
      ),
    );
  }
}

/// Standard iOS 26 Inset Grouped row with press highlight, leading icon, value & chevron.
class HoshiGroupRow extends StatefulWidget {
  final HoshiPalette pal;
  final Widget? leading;
  final String title;
  final String? subtitle;
  final String? value;
  final Widget? trailing;
  final bool showChevron;
  final bool destructive;
  final bool centered;
  final VoidCallback? onTap;
  final VoidCallback? onLongPress;
  final EdgeInsetsGeometry padding;

  const HoshiGroupRow({
    super.key,
    required this.pal,
    this.leading,
    required this.title,
    this.subtitle,
    this.value,
    this.trailing,
    this.showChevron = false,
    this.destructive = false,
    this.centered = false,
    this.onTap,
    this.onLongPress,
    this.padding = const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
  });

  @override
  State<HoshiGroupRow> createState() => _HoshiGroupRowState();
}

class _HoshiGroupRowState extends State<HoshiGroupRow> {
  bool _pressed = false;

  @override
  Widget build(BuildContext context) {
    final pal = widget.pal;
    final interactive = widget.onTap != null || widget.onLongPress != null;
    final titleColor = widget.destructive ? pal.red : pal.label;

    final body = AnimatedContainer(
      duration: const Duration(milliseconds: 90),
      color: _pressed ? pal.pressHighlight : const Color(0x00000000),
      padding: widget.padding,
      constraints: const BoxConstraints(minHeight: 50),
      child: widget.centered
          ? Center(
              child: Text(
                widget.title,
                style: HoshiType.callout(titleColor, weight: FontWeight.w600),
              ),
            )
          : Row(
              children: [
                if (widget.leading != null) ...[
                  widget.leading!,
                  const SizedBox(width: 12),
                ],
                Expanded(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        widget.title,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: HoshiType.callout(titleColor, weight: FontWeight.w500),
                      ),
                      if (widget.subtitle != null && widget.subtitle!.isNotEmpty) ...[
                        const SizedBox(height: 2),
                        Text(
                          widget.subtitle!,
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: HoshiType.footnote(pal.secondaryLabel),
                        ),
                      ],
                    ],
                  ),
                ),
                if (widget.value != null && widget.value!.isNotEmpty) ...[
                  const SizedBox(width: 8),
                  ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 132),
                    child: Text(
                      widget.value!,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      textAlign: TextAlign.end,
                      style: HoshiType.subhead(pal.secondaryLabel),
                    ),
                  ),
                ],
                if (widget.trailing != null) ...[
                  const SizedBox(width: 8),
                  widget.trailing!,
                ],
                if (widget.showChevron) ...[
                  const SizedBox(width: 6),
                  Icon(CupertinoIcons.chevron_right, size: 15, color: pal.tertiaryLabel),
                ],
              ],
            ),
    );

    if (!interactive) return body;
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTapDown: (_) => setState(() => _pressed = true),
      onTapUp: (_) => setState(() => _pressed = false),
      onTapCancel: () => setState(() => _pressed = false),
      onTap: widget.onTap == null
          ? null
          : () {
              HapticFeedback.selectionClick();
              widget.onTap!();
            },
      onLongPress: widget.onLongPress == null
          ? null
          : () {
              HapticFeedback.mediumImpact();
              widget.onLongPress!();
            },
      child: body,
    );
  }
}

/// Weightless Liquid Glass Capsule Segmented Slider:
/// Supports continuous dragging AND tap spring-sliding with pure optical refraction (`droplet_lens.frag`),
/// deferring `onChanged` commit cleanly until finger/mouse release so pages/themes stay steady mid-drag!
class HoshiGlassSegment<T> extends StatefulWidget {
  final HoshiPalette pal;
  final T value;
  final List<(T, String)> options;
  final ValueChanged<T> onChanged;
  final bool dense;

  const HoshiGlassSegment({
    super.key,
    required this.pal,
    required this.value,
    required this.options,
    required this.onChanged,
    this.dense = false,
  });

  @override
  State<HoshiGlassSegment<T>> createState() => _HoshiGlassSegmentState<T>();
}

class _HoshiGlassSegmentState<T> extends State<HoshiGlassSegment<T>>
    with TickerProviderStateMixin {
  late final AnimationController _posCtrl;
  late final AnimationController _lensCtrl;
  late final LiquidJellyController _jelly;
  final GlobalKey _activeLabelsKey = GlobalKey();
  ui.Image? _labelsSnap;
  Size _pillSize = Size.zero;
  bool _dragging = false;
  bool _pointerDown = false;
  bool _capturing = false;
  int _lastHapticIdx = 0;
  Timer? _settleTimer;

  static const _spring = SpringDescription(mass: 1.15, stiffness: 205.0, damping: 16.8);
  static const _chaseSpring = SpringDescription(mass: 1.05, stiffness: 340.0, damping: 21.0);
  static const double _maxRubberBandPx = 13.0;
  double? _chaseDest;
  double _dragGrabOffset = 0.0;

  /// Smooth Apple-style hyperbolic rubber-band overscroll outside `[0, maxIdx]`:
  /// completely eliminates hard wall blocking & dead zones at left/right track borders!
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

  int get _activeIdx {
    final idx = widget.options.indexWhere((o) => o.$1 == widget.value);
    return idx < 0 ? 0 : idx;
  }

  @override
  void initState() {
    super.initState();
    _lastHapticIdx = _activeIdx;
    _jelly = LiquidJellyController(vsync: this, initialPos: _activeIdx.toDouble());
    _posCtrl = AnimationController.unbounded(vsync: this, value: _activeIdx.toDouble())
      ..addListener(() {
        _jelly.samplePosition(_posCtrl.value, explicitVelocity: _posCtrl.velocity);
      });
    _lensCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 230),
      reverseDuration: const Duration(milliseconds: 360),
    );
    // Invariant guard: droplet can NEVER remain stuck open once pointer is released!
    _lensCtrl.addStatusListener((status) {
      if (status == AnimationStatus.completed &&
          !_dragging &&
          !_pointerDown &&
          _settleTimer == null) {
        _settleLens();
      }
    });
    WidgetsBinding.instance.addPostFrameCallback((_) => _captureLabels());
  }

  @override
  void didUpdateWidget(covariant HoshiGlassSegment<T> oldWidget) {
    super.didUpdateWidget(oldWidget);
    final visualsChanged = oldWidget.pal.dark != widget.pal.dark ||
        oldWidget.pal.accent != widget.pal.accent ||
        oldWidget.options.length != widget.options.length ||
        oldWidget.options.map((e) => e.$2).join('|') != widget.options.map((e) => e.$2).join('|');
    if (visualsChanged) {
      WidgetsBinding.instance.addPostFrameCallback((_) => _captureLabels());
    }
    if (oldWidget.value != widget.value && !_dragging) {
      _lastHapticIdx = _activeIdx;
      _glideTo(_activeIdx.toDouble(), withDroplet: false);
    }
  }

  Future<void> _captureLabels() async {
    if (_capturing || !mounted) return;
    _capturing = true;
    try {
      final dpr = MediaQuery.maybeDevicePixelRatioOf(context) ?? 2.0;
      final boundary =
          _activeLabelsKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
      if (boundary != null && boundary.hasSize && !boundary.debugNeedsPaint) {
        final img = await boundary.toImage(pixelRatio: dpr.clamp(1.0, 2.5));
        if (mounted) {
          _labelsSnap?.dispose();
          _labelsSnap = img;
          _pillSize = boundary.size;
        } else {
          img.dispose();
        }
      }
    } catch (_) {
    } finally {
      _capturing = false;
    }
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

  void _scheduleSettle([int ms = 240]) {
    _settleTimer?.cancel();
    _settleTimer = Timer(Duration(milliseconds: ms), () {
      _settleTimer = null;
      if (mounted && !_dragging && !_pointerDown) {
        _settleLens();
      }
    });
  }

  void _glideTo(double target, {required bool withDroplet, double? initialVelocity}) {
    if (withDroplet) {
      unawaited(_captureLabels());
      _bloomLens();
      _scheduleSettle(340);
    } else if (!_dragging && !_pointerDown && (_lensCtrl.value > 0.0 || _lensCtrl.isAnimating)) {
      // Preserve or arm settle timer whenever didUpdateWidget rebuilds during a quick tap!
      _settleTimer ??= Timer(const Duration(milliseconds: 280), () {
        _settleTimer = null;
        if (mounted && !_dragging && !_pointerDown) _settleLens();
      });
    }
    final vel = initialVelocity ?? _posCtrl.velocity;
    final sim = SpringSimulation(_spring, _posCtrl.value, target, vel);
    _posCtrl.animateWith(sim);
  }

  void _chaseTarget(double target) {
    if (_chaseDest != null && (_chaseDest! - target).abs() < 0.02 && _posCtrl.isAnimating) {
      return;
    }
    _chaseDest = target;
    final sim = SpringSimulation(_chaseSpring, _posCtrl.value, target, _posCtrl.velocity);
    _posCtrl.animateWith(sim);
  }

  void _handleDrag(double localDx, double innerW) {
    final count = widget.options.length;
    if (innerW <= 0 || count <= 1) return;
    final segW = innerW / count;
    final maxIdx = (count - 1).toDouble();
    final limitIdx = (_maxRubberBandPx / segW).clamp(0.10, 0.28);

    // Direct-manipulation grab offset relaxes gently so pulling out from an edge responds immediately!
    final raw = ((localDx - segW * 0.5) / segW) - _dragGrabOffset;
    _dragGrabOffset *= 0.90;

    final mapped = _rubberBand(raw, maxIdx, limitIdx);
    final edgePull = raw < 0.0
        ? raw.clamp(-1.2, 0.0)
        : (raw > maxIdx ? (raw - maxIdx).clamp(0.0, 1.2) : 0.0);
    _jelly.setEdgeTension(edgePull);

    final gap = (mapped - _posCtrl.value).abs();
    if (gap > 0.16) {
      // Smooth magnetic catch-up — zero teleport ("闪现") when pressing a far-away option and dragging!
      _chaseTarget(mapped);
    } else {
      _chaseDest = null;
      _posCtrl.stop();
      _posCtrl.value = mapped;
      _jelly.samplePosition(mapped);
    }
    // Stay calm while dragging — haptic tick only, commit on finger release!
    final nearest = mapped.round().clamp(0, count - 1);
    if (nearest != _lastHapticIdx) {
      _lastHapticIdx = nearest;
      HapticFeedback.selectionClick();
    }
  }

  @override
  void dispose() {
    _settleTimer?.cancel();
    _posCtrl.dispose();
    _lensCtrl.dispose();
    _jelly.dispose();
    _labelsSnap?.dispose();
    super.dispose();
  }

  Widget _buildLabelsRow({required bool forceActiveStyle, required bool suppressActive}) {
    final pal = widget.pal;
    final activeIdx = _activeIdx;
    return Row(
      children: List.generate(widget.options.length, (i) {
        final opt = widget.options[i];
        final sel = forceActiveStyle || (!suppressActive && i == activeIdx);
        return Expanded(
          child: Center(
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 4),
              child: Text(
                opt.$2,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: HoshiType.footnote(
                  sel ? pal.label : pal.secondaryLabel,
                  weight: sel ? FontWeight.w600 : FontWeight.w500,
                  tabular: true,
                ).copyWith(fontSize: widget.dense ? 12 : 13),
              ),
            ),
          ),
        );
      }),
    );
  }

  @override
  Widget build(BuildContext context) {
    final pal = widget.pal;
    final count = widget.options.length;
    final h = widget.dense ? 36.0 : 40.0;
    const pad = 3.0;

    return Container(
      width: double.infinity,
      height: h,
      padding: const EdgeInsets.all(pad),
      decoration: ShapeDecoration(
        color: pal.dark ? const Color(0xFF1C1C1E) : const Color(0xFFEBEBF0),
        shape: StadiumBorder(
          side: BorderSide(
            color: pal.dark ? const Color(0x20FFFFFF) : const Color(0x10000000),
            width: 0.6,
          ),
        ),
      ),
      child: LayoutBuilder(
        builder: (context, constraints) {
          final innerW = constraints.maxWidth;
          final innerH = constraints.maxHeight;
          final segW = innerW / math.max(1, count);

          return Listener(
            behavior: HitTestBehavior.translucent,
            onPointerDown: (e) {
              _pointerDown = true;
              _jelly.resetTracking(_posCtrl.value);
              _jelly.triggerImpact(strength: 0.6);
              unawaited(_captureLabels());
              _bloomLens();
              // Immediately & smoothly glide the droplet right over to meet the pressed far-away button!
              final pressedIdx = (e.localPosition.dx / segW).floor().clamp(0, count - 1);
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
                  _settleTimer ??= Timer(const Duration(milliseconds: 240), () {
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
              _glideTo(_activeIdx.toDouble(), withDroplet: false);
              _settleLens();
            },
            child: GestureDetector(
              behavior: HitTestBehavior.opaque,
              onTapUp: (d) {
                _pointerDown = false;
                _chaseDest = null;
                final idx = (d.localPosition.dx / segW).floor().clamp(0, count - 1);
                HapticFeedback.selectionClick();
                if (idx != _activeIdx) {
                  widget.onChanged(widget.options[idx].$1);
                }
                _glideTo(idx.toDouble(), withDroplet: true);
              },
              onTapCancel: () {
                if (!_dragging && !_pointerDown) {
                  _chaseDest = null;
                  _glideTo(_activeIdx.toDouble(), withDroplet: false);
                  _settleLens();
                }
              },
              onHorizontalDragStart: (d) {
                setState(() => _dragging = true);
                unawaited(_captureLabels());
                _bloomLens();
                final rawStart = (d.localPosition.dx - segW * 0.5) / segW;
                _dragGrabOffset = (rawStart - _posCtrl.value).abs() < 0.55
                    ? (rawStart - _posCtrl.value).clamp(-0.38, 0.38)
                    : 0.0;
                _handleDrag(d.localPosition.dx, innerW);
              },
              onHorizontalDragUpdate: (d) {
                _handleDrag(d.localPosition.dx, innerW);
              },
              onHorizontalDragEnd: (d) {
                final finalPos = _chaseDest ?? _posCtrl.value;
                final flingVel = ((d.primaryVelocity ?? 0.0) / math.max(segW, 1.0)).clamp(-8.5, 8.5);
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
                _jelly.triggerImpact(strength: 0.95);
                if (snapIdx != _activeIdx) {
                  widget.onChanged(widget.options[snapIdx].$1);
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
                _glideTo(_activeIdx.toDouble(), withDroplet: false);
              },
              child: Stack(
              fit: StackFit.expand,
              clipBehavior: Clip.none,
              children: [
                // Hidden crisp active-label texture for the weightless GLSL refraction lens
                Positioned.fill(
                  child: ExcludeSemantics(
                    child: IgnorePointer(
                      child: Opacity(
                        opacity: 0.004,
                        child: RepaintBoundary(
                          key: _activeLabelsKey,
                          child: _buildLabelsRow(forceActiveStyle: true, suppressActive: false),
                        ),
                      ),
                    ),
                  ),
                ),

                // Resting spring-gliding capsule thumb (softly squishes inside track when rebounding!)
                AnimatedBuilder(
                  animation: Listenable.merge([_posCtrl, _lensCtrl, _jelly]),
                  builder: (context, _) {
                    final restingAlpha = (1.0 - _lensCtrl.value * 1.15).clamp(0.0, 1.0);
                    if (restingAlpha <= 0.01) return const SizedBox.shrink();
                    final reduceMotion = MediaQuery.disableAnimationsOf(context);
                    final g = _jelly.computeGeometry(gain: 0.62, reduceMotion: reduceMotion);
                    final maxIdx = (count - 1).toDouble();
                    final pos = _posCtrl.value.clamp(-0.18, maxIdx + 0.18);
                    final w = segW * g.scaleX;
                    final th = innerH * g.scaleY;
                    final cx = (pos + 0.5) * segW + g.lagShiftPx * 0.5;
                    final left = math.max(0.0, cx - w * 0.5);
                    final right = math.min(innerW, cx + w * 0.5);
                    final clampedW = math.max(segW * 0.72, right - left);
                    final finalLeft = right - clampedW < 0.0 ? 0.0 : math.min(left, innerW - clampedW);
                    final top = (innerH - th) * 0.5;
                    return Positioned(
                      left: finalLeft,
                      top: top,
                      width: clampedW,
                      height: th,
                      child: IgnorePointer(
                        child: Opacity(
                          opacity: restingAlpha,
                          child: Container(
                            decoration: ShapeDecoration(
                              color: pal.dark ? const Color(0xFF3A3A3C) : const Color(0xFFFFFFFF),
                              shape: StadiumBorder(
                                side: BorderSide(
                                  color: pal.dark ? const Color(0x28FFFFFF) : const Color(0x10000000),
                                  width: 0.6,
                                ),
                              ),
                              shadows: [
                                BoxShadow(
                                  color: const Color(0xFF000000)
                                      .withValues(alpha: pal.dark ? 0.22 : 0.08),
                                  blurRadius: 6,
                                  offset: const Offset(0, 1.5),
                                ),
                              ],
                            ),
                          ),
                        ),
                      ),
                    );
                  },
                ),

                // Base option labels
                Positioned.fill(
                  child: AnimatedBuilder(
                    animation: _lensCtrl,
                    builder: (_, _) => _buildLabelsRow(
                      forceActiveStyle: false,
                      suppressActive: _dragging || _lensCtrl.value > 0.08,
                    ),
                  ),
                ),

                // Apple HIG Geometry-Native Optical Refraction Slider Lens
                // (Freely rubber-bands & bounces smoothly past left/right track borders — zero wall freeze!)
                AnimatedBuilder(
                  animation: Listenable.merge([_posCtrl, _lensCtrl, _jelly]),
                  builder: (context, _) {
                    final rawT = _lensCtrl.value.clamp(0.0, 1.0);
                    if (rawT <= 0.01) return const SizedBox.shrink();
                    final reduceMotion = MediaQuery.disableAnimationsOf(context);
                    final popT = reduceMotion ? rawT : Curves.easeOutBack.transform(rawT);
                    final g = _jelly.computeGeometry(gain: 0.92, reduceMotion: reduceMotion);
                    final maxIdx = (count - 1).toDouble();
                    final limitIdx = (_maxRubberBandPx / math.max(segW, 1.0)).clamp(0.10, 0.28);
                    final pos = _posCtrl.value.clamp(-limitIdx * 1.15, maxIdx + limitIdx * 1.15);
                    final baseW = segW * (1.0 + 0.16 * popT);
                    final baseH = innerH + (widget.dense ? 15.0 : 16.5) * popT;
                    final dropW = baseW * g.scaleX;
                    final dropH = baseH * g.scaleY;
                    final centerX = (pos + 0.5) * segW + g.lagShiftPx * 0.8;
                    final leftOff = centerX - dropW * 0.5;
                    final topOff = (innerH - dropH) * 0.5;

                    return Positioned(
                      left: leftOff,
                      top: topOff,
                      width: dropW,
                      height: dropH,
                      child: IgnorePointer(
                        child: RepaintBoundary(
                          child: CustomPaint(
                            key: const ValueKey('segment_optical_lens'),
                            size: Size(dropW, dropH),
                            painter: _SegmentOpticalLensPainter(
                              pal: pal,
                              program: HoshiGlassEngine.dropletProgram,
                              labelsSnap: _labelsSnap,
                              dropletInPill: Offset(leftOff, topOff),
                              pillSize: _pillSize.width > 0 ? _pillSize : Size(innerW, innerH),
                              intensity: rawT,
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
    );
  }
}

class _SegmentOpticalLensPainter extends CustomPainter {
  final HoshiPalette pal;
  final ui.FragmentProgram? program;
  final ui.Image? labelsSnap;
  final Offset dropletInPill;
  final Size pillSize;
  final double intensity;

  const _SegmentOpticalLensPainter({
    required this.pal,
    required this.program,
    required this.labelsSnap,
    required this.dropletInPill,
    required this.pillSize,
    required this.intensity,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final rect = Offset.zero & size;
    if (program != null && labelsSnap != null) {
      final shader = program!.fragmentShader()
        ..setFloat(0, size.width)
        ..setFloat(1, size.height)
        ..setFloat(2, dropletInPill.dx)
        ..setFloat(3, dropletInPill.dy)
        ..setFloat(4, pillSize.width)
        ..setFloat(5, pillSize.height)
        ..setFloat(6, pal.dark ? 1.0 : 0.0)
        ..setFloat(7, intensity)
        ..setImageSampler(0, labelsSnap!);
      canvas.drawRect(rect, Paint()..shader = shader);
      return;
    }

    final r = math.min(size.width, size.height) * 0.5;
    final rrect = RRect.fromRectAndRadius(rect.deflate(0.6), Radius.circular(r));
    canvas.drawRRect(
      rrect,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 0.8
        ..color = const Color(0x66FFFFFF).withValues(alpha: 0.55 * intensity),
    );
  }

  @override
  bool shouldRepaint(covariant _SegmentOpticalLensPainter old) => true;
}

/// Clean Apple empty state block.
class HoshiEmptyCard extends StatelessWidget {
  final HoshiPalette pal;
  final IconData icon;
  final String title;
  final String subtitle;
  final String? actionLabel;
  final VoidCallback? onAction;

  const HoshiEmptyCard({
    super.key,
    required this.pal,
    required this.icon,
    required this.title,
    required this.subtitle,
    this.actionLabel,
    this.onAction,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 28, vertical: 32),
      child: Column(
        children: [
          Icon(icon, size: 42, color: pal.tertiaryLabel),
          const SizedBox(height: 12),
          Text(
            title,
            textAlign: TextAlign.center,
            style: HoshiType.headline(pal.label),
          ),
          const SizedBox(height: 5),
          Text(
            subtitle,
            textAlign: TextAlign.center,
            style: HoshiType.footnote(pal.secondaryLabel),
          ),
          if (actionLabel != null && onAction != null) ...[
            const SizedBox(height: 16),
            HoshiSecondaryButton(
              pal: pal,
              label: actionLabel!,
              compact: true,
              onPressed: onAction,
            ),
          ],
        ],
      ),
    );
  }
}

/// Crisp Apple-style thin linear capsule progress bar.
class HoshiProgressBar extends StatelessWidget {
  final HoshiPalette pal;
  final double value;
  final Color? color;
  final double height;

  const HoshiProgressBar({
    super.key,
    required this.pal,
    required this.value,
    this.color,
    this.height = 5.5,
  });

  @override
  Widget build(BuildContext context) {
    final clamped = value.clamp(0.0, 1.0);
    return LayoutBuilder(
      builder: (context, constraints) {
        final w = constraints.maxWidth.isFinite ? constraints.maxWidth : 120.0;
        return Container(
          height: height,
          decoration: ShapeDecoration(
            color: pal.surfaceSecondary,
            shape: const StadiumBorder(),
          ),
          alignment: Alignment.centerLeft,
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 260),
            curve: Curves.easeOutCubic,
            width: math.max(height, w * clamped),
            height: height,
            decoration: ShapeDecoration(
              color: color ?? pal.accent,
              shape: const StadiumBorder(),
            ),
          ),
        );
      },
    );
  }
}

/// Authentic Apple App Store / Safari Downloads circular progress ring.
class HoshiRingProgress extends StatelessWidget {
  final double progress;
  final Color color;
  final Color trackColor;
  final double size;
  final double strokeWidth;
  final Widget? child;

  const HoshiRingProgress({
    super.key,
    required this.progress,
    required this.color,
    required this.trackColor,
    this.size = 38,
    this.strokeWidth = 3,
    this.child,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: size,
      height: size,
      child: CustomPaint(
        painter: _RingPainter(
          progress: progress.clamp(0.0, 1.0),
          color: color,
          trackColor: trackColor,
          strokeWidth: strokeWidth,
        ),
        child: Center(child: child),
      ),
    );
  }
}

class _RingPainter extends CustomPainter {
  final double progress;
  final Color color;
  final Color trackColor;
  final double strokeWidth;

  const _RingPainter({
    required this.progress,
    required this.color,
    required this.trackColor,
    required this.strokeWidth,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final center = Offset(size.width / 2, size.height / 2);
    final radius = (math.min(size.width, size.height) - strokeWidth) / 2;
    final trackPaint = Paint()
      ..color = trackColor
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeWidth;
    final activePaint = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeWidth
      ..strokeCap = StrokeCap.round;

    canvas.drawCircle(center, radius, trackPaint);
    if (progress > 0) {
      canvas.drawArc(
        Rect.fromCircle(center: center, radius: radius),
        -math.pi / 2,
        2 * math.pi * progress,
        false,
        activePaint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _RingPainter oldDelegate) =>
      oldDelegate.progress != progress ||
      oldDelegate.color != color ||
      oldDelegate.trackColor != trackColor;
}
