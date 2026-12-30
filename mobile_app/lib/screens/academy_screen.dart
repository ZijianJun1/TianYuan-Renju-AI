import 'package:cupertino_ui/cupertino_ui.dart';
import '../core/renju_controller.dart';
import '../core/renju_models.dart';
import '../theme/hoshi_theme.dart';
import '../widgets/ios/ios_glass.dart';
import '../widgets/ios/ios_group.dart';
import '../widgets/ios/ios_press_scale.dart';
import '../widgets/renju_board_widget.dart';

class AcademyScreen extends StatefulWidget {
  final RenjuController ctrl;
  const AcademyScreen({super.key, required this.ctrl});

  @override
  State<AcademyScreen> createState() => _AcademyScreenState();
}

class _AcademyScreenState extends State<AcademyScreen> {
  int _filter = 0; // 0=全部26, 1=直止13, 2=斜止13

  @override
  Widget build(BuildContext context) {
    final ctrl = widget.ctrl;
    final pal = ctrl.palette;
    final botPad = MediaQuery.of(context).padding.bottom;

    final list = switch (_filter) {
      1 => kRifOpenings.where((e) => e.type == '直止').toList(),
      2 => kRifOpenings.where((e) => e.type == '斜止').toList(),
      _ => kRifOpenings,
    };

    return CustomScrollView(
      physics: const BouncingScrollPhysics(parent: AlwaysScrollableScrollPhysics()),
      slivers: [
        HoshiGlassSliverHeader(
          pal: pal,
          title: '开局',
        ),

        // 1. RIF 9.3 Interactive Forbidden Lab (Clean section eyebrow + refined 2x2 cards)
        SliverToBoxAdapter(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              HoshiSectionHeader(
                pal: pal,
                title: 'RIF 9.3 禁手透视实验室',
                padding: const EdgeInsets.fromLTRB(22, 4, 18, 10),
              ),
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                child: GridView.builder(
                  padding: EdgeInsets.zero,
                  shrinkWrap: true,
                  physics: const NeverScrollableScrollPhysics(),
                  gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
                    crossAxisCount: 2,
                    mainAxisSpacing: 10,
                    crossAxisSpacing: 10,
                    childAspectRatio: 1.56,
                  ),
                  itemCount: kForbiddenDemos.length,
                  itemBuilder: (context, idx) {
                    final d = kForbiddenDemos[idx];
                    final col = idx == 3 ? pal.green : pal.red;
                    return HoshiPressScale(
                      onTap: () => ctrl.loadForbiddenDemo(d),
                      child: Container(
                        padding: const EdgeInsets.all(13),
                        decoration: ShapeDecoration(
                          color: pal.dark ? pal.surface : pal.surfaceElevated,
                          shape: HoshiRadii.squircle(
                            18,
                            side: BorderSide(
                              color: pal.dark ? const Color(0x1CFFFFFF) : const Color(0x14000000),
                              width: 0.65,
                            ),
                          ),
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Container(
                                  width: 24,
                                  height: 24,
                                  decoration: ShapeDecoration(
                                    color: col.withValues(alpha: 0.16),
                                    shape: HoshiRadii.squircle(7),
                                  ),
                                  alignment: Alignment.center,
                                  child: Icon(
                                    idx == 3
                                        ? CupertinoIcons.checkmark_shield_fill
                                        : CupertinoIcons.xmark_shield_fill,
                                    size: 14,
                                    color: col,
                                  ),
                                ),
                                const SizedBox(width: 7),
                                Expanded(
                                  child: Text(
                                    d.title,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: HoshiType.subhead(pal.label, weight: FontWeight.w600),
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 6),
                            Expanded(
                              child: Text(
                                d.subtitle,
                                maxLines: 2,
                                overflow: TextOverflow.ellipsis,
                                style: HoshiType.caption2(pal.secondaryLabel, weight: FontWeight.w400),
                              ),
                            ),
                            Row(
                              children: [
                                Text(
                                  '载入棋盘实测',
                                  style: HoshiType.caption2(pal.accent, weight: FontWeight.w600),
                                ),
                                const SizedBox(width: 2),
                                Icon(CupertinoIcons.chevron_right, size: 10, color: pal.accent),
                              ],
                            ),
                          ],
                        ),
                      ),
                    );
                  },
                ),
              ),
            ],
          ),
        ),

        // 2. 26 Official RIF Openings Encyclopedia
        SliverToBoxAdapter(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              HoshiSectionHeader(
                pal: pal,
                title: '法定 26 种国际连珠开局',
                padding: const EdgeInsets.fromLTRB(22, 22, 18, 10),
              ),
              Padding(
                padding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
                child: HoshiGlassSegment<int>(
                  pal: pal,
                  value: _filter,
                  options: const [(0, '全部 26'), (1, '直止 13'), (2, '斜止 13')],
                  onChanged: (v) => setState(() => _filter = v),
                ),
              ),
            ],
          ),
        ),

        SliverPadding(
          padding: EdgeInsets.fromLTRB(16, 0, 16, botPad + 114),
          sliver: SliverGrid(
            gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
              crossAxisCount: 2,
              mainAxisSpacing: 10,
              crossAxisSpacing: 10,
              childAspectRatio: 1.95,
            ),
            delegate: SliverChildBuilderDelegate(
              (context, idx) {
                final op = list[idx];
                return HoshiPressScale(
                  onTap: () {
                    ctrl.setTab(0);
                    ctrl.startNewGame(openingCode: op.code);
                  },
                  child: Container(
                    padding: const EdgeInsets.all(10),
                    decoration: ShapeDecoration(
                      color: pal.dark ? pal.surface : pal.surfaceElevated,
                      shape: HoshiRadii.squircle(
                        18,
                        side: BorderSide(
                          color: pal.dark ? const Color(0x1CFFFFFF) : const Color(0x14000000),
                          width: 0.6,
                        ),
                      ),
                    ),
                    child: Row(
                      children: [
                        MiniOpeningBoard(opening: op, size: 54),
                        const SizedBox(width: 9),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            mainAxisAlignment: MainAxisAlignment.center,
                            children: [
                              Text(
                                '${op.code} ${op.name}',
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: HoshiType.subhead(pal.label, weight: FontWeight.w700),
                              ),
                              const SizedBox(height: 2),
                              Text(
                                '${op.type}打法',
                                style: HoshiType.caption2(pal.accent, weight: FontWeight.w600)
                                    .copyWith(fontSize: 10.5),
                              ),
                              const SizedBox(height: 2),
                              Text(
                                op.note,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: HoshiType.caption2(pal.secondaryLabel, weight: FontWeight.w400)
                                    .copyWith(fontSize: 10.5),
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                );
              },
              childCount: list.length,
            ),
          ),
        ),
      ],
    );
  }
}
