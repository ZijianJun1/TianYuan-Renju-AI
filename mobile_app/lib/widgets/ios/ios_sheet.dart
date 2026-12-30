import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/services.dart';
import '../../theme/hoshi_theme.dart';
import 'ios_glass.dart';

/// Silky 60fps Liquid Glass presentation sheet:
/// Uses a clean lightweight scrim (avoiding full-screen per-frame dynamic-sigma BackdropFilter stutter)
/// and crisp spring slide open/close timing for zero-lag open & dismiss!
Future<T?> showHoshiSheet<T>({
  required BuildContext context,
  required HoshiPalette pal,
  required WidgetBuilder builder,
  bool expandHeight = false,
  double maxHeightFraction = 0.90,
}) {
  HapticFeedback.lightImpact();
  return Navigator.of(context, rootNavigator: true).push<T>(
    PageRouteBuilder<T>(
      opaque: false,
      barrierDismissible: true,
      barrierLabel: '关闭',
      barrierColor: const Color(0xFF000000).withValues(alpha: pal.dark ? 0.56 : 0.30),
      transitionDuration: const Duration(milliseconds: 250),
      reverseTransitionDuration: const Duration(milliseconds: 190),
      pageBuilder: (ctx, animation, secondaryAnimation) {
        final mq = MediaQuery.of(ctx);
        final maxH = mq.size.height * maxHeightFraction;
        final shape = RoundedSuperellipseBorder(
          borderRadius: const BorderRadius.vertical(top: Radius.circular(HoshiRadii.sheet)),
          side: BorderSide(color: pal.glassBorder, width: 0.9),
        );
        return AnimatedPadding(
          duration: const Duration(milliseconds: 160),
          curve: Curves.easeOutCubic,
          padding: EdgeInsets.only(bottom: mq.viewInsets.bottom),
          child: Align(
            alignment: Alignment.bottomCenter,
            child: ConstrainedBox(
              constraints: BoxConstraints(
                maxHeight: maxH,
                minHeight: expandHeight ? maxH : 0,
              ),
              child: ClipPath(
                clipper: ShapeBorderClipper(shape: shape),
                child: HoshiCanvasBackground(
                  pal: pal,
                  grouped: true,
                  child: Column(
                    mainAxisSize: expandHeight ? MainAxisSize.max : MainAxisSize.min,
                    children: [
                      Padding(
                        padding: const EdgeInsets.only(top: 10, bottom: 6),
                        child: Container(
                          width: 38,
                          height: 5,
                          decoration: ShapeDecoration(
                            color: pal.tertiaryLabel.withValues(alpha: 0.45),
                            shape: const StadiumBorder(),
                          ),
                        ),
                      ),
                      if (expandHeight)
                        Expanded(child: builder(ctx))
                      else
                        Flexible(child: builder(ctx)),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
      },
      transitionsBuilder: (ctx, animation, secondaryAnimation, child) {
        final slide = CurvedAnimation(
          parent: animation,
          curve: Curves.easeOutCubic,
          reverseCurve: Curves.easeInCubic,
        );
        return SlideTransition(
          position: Tween<Offset>(
            begin: const Offset(0, 1),
            end: Offset.zero,
          ).animate(slide),
          child: child,
        );
      },
    ),
  );
}

/// Sheet Header: Floating Circular Close (×) | Title | Optional Tinted Circular/Pill Action.
class HoshiSheetHeader extends StatelessWidget {
  final HoshiPalette pal;
  final String title;
  final String leadingLabel;
  final VoidCallback? onLeading;
  final String? trailingLabel;
  final IconData? trailingIcon;
  final VoidCallback? onTrailing;

  const HoshiSheetHeader({
    super.key,
    required this.pal,
    required this.title,
    this.leadingLabel = '取消',
    this.onLeading,
    this.trailingLabel,
    this.trailingIcon,
    this.onTrailing,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 4, 16, 10),
      child: Row(
        children: [
          HoshiGlassCircleButton(
            pal: pal,
            icon: CupertinoIcons.xmark,
            size: 36,
            iconSize: 16,
            onTap: onLeading ?? () => Navigator.of(context).pop(),
          ),
          Expanded(
            child: Text(
              title,
              textAlign: TextAlign.center,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: HoshiType.headline(pal.label),
            ),
          ),
          if (trailingIcon != null && onTrailing != null)
            HoshiGlassCircleButton(
              pal: pal,
              icon: trailingIcon!,
              size: 36,
              iconSize: 17,
              tinted: true,
              onTap: onTrailing,
            )
          else if (trailingLabel != null && onTrailing != null)
            HoshiGlassPillButton(
              pal: pal,
              label: trailingLabel!,
              tinted: true,
              onTap: onTrailing,
            )
          else
            const SizedBox(width: 36),
        ],
      ),
    );
  }
}
