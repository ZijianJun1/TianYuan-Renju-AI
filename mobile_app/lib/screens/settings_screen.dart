import 'package:cupertino_ui/cupertino_ui.dart';
import '../core/renju_controller.dart';
import '../core/renju_models.dart';
import '../theme/hoshi_theme.dart';
import '../widgets/ios/ios_glass.dart';
import '../widgets/ios/ios_group.dart';
import '../widgets/ios/ios_press_scale.dart';
import '../widgets/tianyuan_emblem.dart';

class SettingsScreen extends StatelessWidget {
  final RenjuController ctrl;
  const SettingsScreen({super.key, required this.ctrl});

  @override
  Widget build(BuildContext context) {
    final pal = ctrl.palette;
    final botPad = MediaQuery.of(context).padding.bottom;

    return CustomScrollView(
      physics: const BouncingScrollPhysics(parent: AlwaysScrollableScrollPhysics()),
      slivers: [
        HoshiGlassSliverHeader(
          pal: pal,
          title: '设置',
        ),
        SliverToBoxAdapter(
          child: Padding(
            padding: EdgeInsets.only(bottom: botPad + 114),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                // 1. Clean Account-Style Engine Summary Card (no garish borders, no PC GPU names)
                Padding(
                  padding: const EdgeInsets.only(top: 2),
                  child: HoshiInsetGroup(
                    pal: pal,
                    radius: HoshiRadii.card,
                    children: [
                      HoshiGroupRow(
                        pal: pal,
                        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 15),
                        leading: const TianYuanEmblem(size: 52, elevated: false),
                        title: '天元 · 国际连珠',
                        subtitle:
                            '${ctrl.bridge.backendName} · Elo ${ctrl.bridge.engineElo} · ${ctrl.bridge.bookCount} 开局库',
                      ),
                    ],
                  ),
                ),

                // 2. 4 Flagship Themes + Light/Dark Switch
                HoshiSectionHeader(pal: pal, title: '外观与主题'),
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 16),
                  child: Column(
                    children: [
                      HoshiGlassSegment<bool>(
                        pal: pal,
                        value: ctrl.darkMode,
                        options: const [(false, '浅色模式'), (true, '深色模式')],
                        onChanged: ctrl.setDarkMode,
                      ),
                      const SizedBox(height: 10),
                      GridView.count(
                        padding: EdgeInsets.zero,
                        shrinkWrap: true,
                        physics: const NeverScrollableScrollPhysics(),
                        crossAxisCount: 2,
                        mainAxisSpacing: 10,
                        crossAxisSpacing: 10,
                        childAspectRatio: 2.15,
                        children: HoshiSceneTheme.values.map((t) {
                          final tp = HoshiPalette.resolve(t, ctrl.darkMode);
                          final chosen = ctrl.sceneTheme == t;
                          return HoshiPressScale(
                            onTap: () => ctrl.setSceneTheme(t),
                            child: Container(
                              padding: const EdgeInsets.all(11),
                              decoration: ShapeDecoration(
                                color: tp.surface,
                                shape: HoshiRadii.squircle(
                                  18,
                                  side: BorderSide(
                                    color: chosen ? pal.accent : pal.separator,
                                    width: chosen ? 1.8 : 0.7,
                                  ),
                                ),
                              ),
                              child: Row(
                                children: [
                                  Container(
                                    width: 30,
                                    height: 30,
                                    decoration: BoxDecoration(
                                      shape: BoxShape.circle,
                                      gradient: LinearGradient(
                                        begin: Alignment.topLeft,
                                        end: Alignment.bottomRight,
                                        colors: [tp.auroraA, tp.auroraB],
                                      ),
                                    ),
                                    child: chosen
                                        ? const Icon(CupertinoIcons.checkmark,
                                            size: 15, color: Color(0xFFFFFFFF))
                                        : null,
                                  ),
                                  const SizedBox(width: 10),
                                  Expanded(
                                    child: Column(
                                      crossAxisAlignment: CrossAxisAlignment.start,
                                      mainAxisAlignment: MainAxisAlignment.center,
                                      children: [
                                        Text(
                                          tp.themeName,
                                          maxLines: 1,
                                          overflow: TextOverflow.ellipsis,
                                          style: HoshiType.footnote(tp.label, weight: FontWeight.w600),
                                        ),
                                        Text(
                                          chosen ? '正在使用' : '点按切换',
                                          style: HoshiType.caption2(
                                            chosen ? tp.accent : tp.secondaryLabel,
                                            weight: FontWeight.w500,
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          );
                        }).toList(),
                      ),
                    ],
                  ),
                ),

                // 3. 4 Board Materials
                HoshiSectionHeader(pal: pal, title: '棋盘材质'),
                HoshiInsetGroup(
                  pal: pal,
                  dividerIndent: 58,
                  children: BoardMaterial.values.map((m) {
                    final sel = ctrl.boardMaterial == m;
                    return HoshiGroupRow(
                      pal: pal,
                      leading: Container(
                        width: 30,
                        height: 30,
                        decoration: ShapeDecoration(
                          shape: HoshiRadii.squircle(9),
                          gradient: LinearGradient(
                            begin: Alignment.topLeft,
                            end: Alignment.bottomRight,
                            colors: [m.bgTop, m.bgBottom],
                          ),
                        ),
                      ),
                      title: m.title,
                      subtitle: m.subtitle,
                      trailing: sel ? Icon(CupertinoIcons.checkmark, size: 17, color: pal.accent) : null,
                      onTap: () => ctrl.setBoardMaterial(m),
                    );
                  }).toList(),
                ),

                // 4. Touch Interaction & Audio Toggles
                HoshiSectionHeader(pal: pal, title: '手势、显示与声学'),
                HoshiInsetGroup(
                  pal: pal,
                  dividerIndent: 58,
                  children: [
                    HoshiGroupRow(
                      pal: pal,
                      leading: HoshiIconBadge(icon: CupertinoIcons.hand_draw_fill, color: pal.accent),
                      title: '防误触二次确认落子',
                      subtitle: '点选交叉点弹出准星，二次点按或点确认按钮落子',
                      trailing: CupertinoSwitch(
                        value: ctrl.placementMode == PlacementMode.confirm,
                        activeTrackColor: pal.green,
                        onChanged: (v) => ctrl.setPlacementMode(
                          v ? PlacementMode.confirm : PlacementMode.instant,
                        ),
                      ),
                    ),
                    HoshiGroupRow(
                      pal: pal,
                      leading: HoshiIconBadge(icon: CupertinoIcons.number, color: pal.indigo),
                      title: '显示棋子手数编号',
                      trailing: CupertinoSwitch(
                        value: ctrl.showMoveNums,
                        activeTrackColor: pal.green,
                        onChanged: (_) => ctrl.toggleMoveNums(),
                      ),
                    ),
                    HoshiGroupRow(
                      pal: pal,
                      leading: HoshiIconBadge(icon: CupertinoIcons.speaker_2_fill, color: pal.orange),
                      title: '物理木石落子音效',
                      trailing: CupertinoSwitch(
                        value: ctrl.soundEnabled,
                        activeTrackColor: pal.green,
                        onChanged: (_) => ctrl.toggleSound(),
                      ),
                    ),
                    HoshiGroupRow(
                      pal: pal,
                      leading: HoshiIconBadge(icon: CupertinoIcons.waveform, color: pal.teal),
                      title: '触感反馈',
                      trailing: CupertinoSwitch(
                        value: ctrl.hapticsEnabled,
                        activeTrackColor: pal.green,
                        onChanged: (_) => ctrl.toggleHaptics(),
                      ),
                    ),
                  ],
                ),

                // 5. About & Open-Source Attribution
                HoshiSectionHeader(pal: pal, title: '关于天元'),
                HoshiInsetGroup(
                  pal: pal,
                  dividerIndent: 16,
                  children: [
                    HoshiGroupRow(
                      pal: pal,
                      title: '神经网络架构',
                      value: 'StarDome-v7 13.7M',
                    ),
                    HoshiGroupRow(
                      pal: pal,
                      title: '规则与杀棋内核',
                      value: 'C++20 DAG-MCTS · 40层 df-pn',
                    ),
                    HoshiGroupRow(
                      pal: pal,
                      title: '内置职业名局',
                      value: '${ctrl.proClassics.length} 局',
                    ),
                    HoshiGroupRow(
                      pal: pal,
                      title: '版本号',
                      value: 'v2.0.0',
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }
}
