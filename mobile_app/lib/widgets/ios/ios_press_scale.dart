import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/services.dart';
import '../../theme/hoshi_theme.dart';
import 'ios_glass.dart';

/// Genuine Apple tactile gel-spring press wrapper (replaces Material InkWell ripples).
class HoshiPressScale extends StatefulWidget {
  final Widget child;
  final VoidCallback? onTap;
  final VoidCallback? onLongPress;
  final double pressedScale;
  final bool haptic;

  const HoshiPressScale({
    super.key,
    required this.child,
    this.onTap,
    this.onLongPress,
    this.pressedScale = 0.968,
    this.haptic = true,
  });

  @override
  State<HoshiPressScale> createState() => _HoshiPressScaleState();
}

class _HoshiPressScaleState extends State<HoshiPressScale> {
  bool _pressed = false;

  void _setPressed(bool v) {
    if (_pressed == v) return;
    setState(() => _pressed = v);
  }

  @override
  Widget build(BuildContext context) {
    final enabled = widget.onTap != null || widget.onLongPress != null;
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTapDown: enabled ? (_) => _setPressed(true) : null,
      onTapUp: enabled ? (_) => _setPressed(false) : null,
      onTapCancel: enabled ? () => _setPressed(false) : null,
      onTap: widget.onTap == null
          ? null
          : () {
              if (widget.haptic) HapticFeedback.lightImpact();
              widget.onTap!();
            },
      onLongPress: widget.onLongPress == null
          ? null
          : () {
              if (widget.haptic) HapticFeedback.mediumImpact();
              widget.onLongPress!();
            },
      child: AnimatedScale(
        scale: _pressed ? widget.pressedScale : 1.0,
        duration: Duration(milliseconds: _pressed ? 95 : 260),
        curve: _pressed ? Curves.easeOut : Curves.easeOutBack,
        child: AnimatedOpacity(
          opacity: _pressed ? 0.90 : 1.0,
          duration: const Duration(milliseconds: 95),
          child: widget.child,
        ),
      ),
    );
  }
}

/// Authentic iOS 26 Full-Capsule (Stadium) Liquid Glass Tinted Primary CTA Button.
class HoshiPrimaryButton extends StatelessWidget {
  final HoshiPalette pal;
  final String label;
  final IconData? icon;
  final VoidCallback? onPressed;
  final bool busy;
  final Color? color;
  final bool compact;

  const HoshiPrimaryButton({
    super.key,
    required this.pal,
    required this.label,
    this.icon,
    required this.onPressed,
    this.busy = false,
    this.color,
    this.compact = false,
  });

  @override
  Widget build(BuildContext context) {
    final bg = color ?? pal.accent;
    final fg = color != null ? const Color(0xFFFFFFFF) : pal.onAccent;
    final disabled = onPressed == null || busy;

    return HoshiPressScale(
      pressedScale: 0.974,
      onTap: disabled ? null : onPressed,
      child: AnimatedOpacity(
        duration: const Duration(milliseconds: 160),
        opacity: disabled ? 0.48 : 1.0,
        child: SizedBox(
          height: compact ? 42 : 52,
          child: HoshiLiquidGlass(
            pal: pal,
            radius: HoshiRadii.pill,
            blurSigma: 18,
            tintColor: bg,
            variant: HoshiGlassVariant.tinted,
            padding: EdgeInsets.symmetric(horizontal: compact ? 18 : 22),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              mainAxisSize: compact ? MainAxisSize.min : MainAxisSize.max,
              children: [
                if (busy) ...[
                  CupertinoActivityIndicator(radius: 9, color: fg),
                  const SizedBox(width: 8),
                ] else if (icon != null) ...[
                  Icon(icon, size: compact ? 16 : 18, color: fg),
                  const SizedBox(width: 7),
                ],
                Flexible(
                  child: Text(
                    label,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: HoshiType.headline(fg).copyWith(fontSize: compact ? 14 : 16),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

/// iOS 26 Translucent Glass Capsule Secondary Button.
class HoshiSecondaryButton extends StatelessWidget {
  final HoshiPalette pal;
  final String label;
  final IconData? icon;
  final VoidCallback? onPressed;
  final Color? tint;
  final bool compact;

  const HoshiSecondaryButton({
    super.key,
    required this.pal,
    required this.label,
    this.icon,
    required this.onPressed,
    this.tint,
    this.compact = false,
  });

  @override
  Widget build(BuildContext context) {
    final c = tint ?? pal.accent;
    return HoshiPressScale(
      pressedScale: 0.974,
      onTap: onPressed,
      child: SizedBox(
        height: compact ? 40 : 48,
        child: HoshiLiquidGlass(
          pal: pal,
          radius: HoshiRadii.pill,
          blurSigma: 20,
          elevatedShadow: false,
          tintColor: c.withValues(alpha: pal.dark ? 0.22 : 0.13),
          variant: HoshiGlassVariant.regular,
          padding: EdgeInsets.symmetric(horizontal: compact ? 16 : 20),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            mainAxisSize: compact ? MainAxisSize.min : MainAxisSize.max,
            children: [
              if (icon != null) ...[
                Icon(icon, size: compact ? 15 : 17, color: c),
                const SizedBox(width: 6),
              ],
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: HoshiType.callout(c, weight: FontWeight.w600)
                      .copyWith(fontSize: compact ? 13.5 : 15.5),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Luminous iOS 26 Orb / Squircle icon badge with glass depth highlight (replaces flat MIUI blocks).
class HoshiIconBadge extends StatelessWidget {
  final IconData icon;
  final Color color;
  final double size;
  final double? iconSize;
  final bool soft;
  final bool circular;

  const HoshiIconBadge({
    super.key,
    required this.icon,
    required this.color,
    this.size = 32,
    this.iconSize,
    this.soft = false,
    this.circular = false,
  });

  @override
  Widget build(BuildContext context) {
    final shape = circular ? const CircleBorder() : HoshiRadii.squircle(size * 0.28);
    return Container(
      width: size,
      height: size,
      decoration: ShapeDecoration(
        shape: shape,
        gradient: soft
            ? LinearGradient(
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
                colors: [
                  color.withValues(alpha: 0.24),
                  color.withValues(alpha: 0.12),
                ],
              )
            : LinearGradient(
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
                colors: [
                  Color.lerp(color, const Color(0xFFFFFFFF), 0.24)!,
                  color,
                  Color.lerp(color, const Color(0xFF000000), 0.12)!,
                ],
                stops: const [0.0, 0.55, 1.0],
              ),
        shadows: soft
            ? null
            : [
                BoxShadow(
                  color: color.withValues(alpha: 0.30),
                  blurRadius: 10,
                  offset: const Offset(0, 4),
                ),
              ],
      ),
      alignment: Alignment.center,
      child: Icon(
        icon,
        size: iconSize ?? size * 0.52,
        color: soft ? color : const Color(0xFFFFFFFF),
      ),
    );
  }
}
