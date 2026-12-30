import 'package:cupertino_ui/cupertino_ui.dart';
import '../../theme/hoshi_theme.dart';
import 'ios_glass.dart';

/// Dynamic Island-style centered floating Liquid Glass notification pill.
class HoshiDynamicToast extends StatelessWidget {
  final HoshiPalette pal;
  final String? message;
  final bool isError;
  final VoidCallback onDismiss;

  const HoshiDynamicToast({
    super.key,
    required this.pal,
    required this.message,
    required this.isError,
    required this.onDismiss,
  });

  @override
  Widget build(BuildContext context) {
    final visible = message != null && message!.isNotEmpty;
    final tint = isError ? pal.red : pal.accent;

    return IgnorePointer(
      ignoring: !visible,
      child: AnimatedSlide(
        duration: const Duration(milliseconds: 300),
        curve: visible ? Curves.easeOutBack : Curves.easeInCubic,
        offset: visible ? Offset.zero : const Offset(0, -1.35),
        child: AnimatedOpacity(
          duration: const Duration(milliseconds: 220),
          opacity: visible ? 1.0 : 0.0,
          child: SafeArea(
            bottom: false,
            child: Padding(
              padding: const EdgeInsets.only(top: 6, left: 24, right: 24),
              child: Align(
                alignment: Alignment.topCenter,
                child: Dismissible(
                  key: ValueKey(message ?? '_empty_toast'),
                  direction: DismissDirection.up,
                  onDismissed: (_) => onDismiss(),
                  child: GestureDetector(
                    onTap: onDismiss,
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 340),
                      child: HoshiLiquidGlass(
                        pal: pal,
                        radius: HoshiRadii.pill,
                        blurSigma: 26,
                        padding: const EdgeInsets.symmetric(horizontal: 15, vertical: 10),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(
                              isError
                                  ? CupertinoIcons.exclamationmark_circle_fill
                                  : CupertinoIcons.checkmark_circle_fill,
                              size: 16,
                              color: tint,
                            ),
                            const SizedBox(width: 8),
                            Flexible(
                              child: Text(
                                message ?? '',
                                maxLines: 2,
                                overflow: TextOverflow.ellipsis,
                                style: HoshiType.footnote(pal.label, weight: FontWeight.w600),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
