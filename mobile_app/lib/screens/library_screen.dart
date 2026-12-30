import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/services.dart';
import '../core/renju_controller.dart';
import '../core/renju_models.dart';
import '../theme/hoshi_theme.dart';
import '../widgets/ios/ios_glass.dart';
import '../widgets/ios/ios_group.dart';
import '../widgets/ios/ios_press_scale.dart';

class LibraryScreen extends StatefulWidget {
  final RenjuController ctrl;
  const LibraryScreen({super.key, required this.ctrl});

  @override
  State<LibraryScreen> createState() => _LibraryScreenState();
}

class _LibraryScreenState extends State<LibraryScreen> {
  int _tab = 0; // 0 = 世界职业名局, 1 = 我的对局
  String _query = '';
  final TextEditingController _searchCtrl = TextEditingController();

  @override
  void dispose() {
    _searchCtrl.dispose();
    super.dispose();
  }

  Future<void> _confirmDeleteGame(BuildContext context, ProClassicGame g) async {
    HapticFeedback.mediumImpact();
    final pal = widget.ctrl.palette;
    await showCupertinoDialog<void>(
      context: context,
      builder: (ctx) => CupertinoAlertDialog(
        title: Text(
          '删除这局棋谱？',
          style: HoshiType.headline(pal.label),
        ),
        content: Padding(
          padding: const EdgeInsets.only(top: 6),
          child: Text(
            '「${g.blackName} vs ${g.whiteName} · 共 ${g.moves.length} 手」删除后无法恢复。',
            style: HoshiType.footnote(pal.secondaryLabel),
          ),
        ),
        actions: [
          CupertinoDialogAction(
            onPressed: () => Navigator.of(ctx).pop(),
            child: Text(
              '取消',
              style: HoshiType.callout(pal.accent, weight: FontWeight.w500),
            ),
          ),
          CupertinoDialogAction(
            isDestructiveAction: true,
            onPressed: () async {
              Navigator.of(ctx).pop();
              await widget.ctrl.deleteSavedGame(g.id);
              widget.ctrl.showBanner('已删除棋谱', seconds: 2);
            },
            child: Text(
              '确认删除',
              style: HoshiType.callout(pal.red, weight: FontWeight.w600),
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ctrl = widget.ctrl;
    final pal = ctrl.palette;
    final botPad = MediaQuery.of(context).padding.bottom;

    final source = _tab == 0 ? ctrl.proClassics : ctrl.savedGames;
    final q = _query.trim().toLowerCase();
    final filtered = q.isEmpty
        ? source
        : source.where((g) {
            return g.title.toLowerCase().contains(q) ||
                g.blackName.toLowerCase().contains(q) ||
                g.whiteName.toLowerCase().contains(q) ||
                g.openingName.toLowerCase().contains(q) ||
                g.tournament.toLowerCase().contains(q);
          }).toList();

    return CustomScrollView(
      physics: const BouncingScrollPhysics(parent: AlwaysScrollableScrollPhysics()),
      slivers: [
        HoshiGlassSliverHeader(
          pal: pal,
          title: '棋谱',
          trailing: HoshiGlassCircleButton(
            pal: pal,
            icon: CupertinoIcons.square_arrow_down,
            size: 38,
            iconSize: 19,
            onTap: ctrl.saveCurrentGameManually,
          ),
        ),
        SliverToBoxAdapter(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(16, 2, 16, 12),
            child: Column(
              children: [
                CupertinoSearchTextField(
                  controller: _searchCtrl,
                  placeholder: '搜索开局、棋手或赛事…',
                  style: HoshiType.subhead(pal.label),
                  placeholderStyle: HoshiType.subhead(pal.tertiaryLabel),
                  backgroundColor: pal.dark ? pal.surface : pal.surfaceSecondary,
                  borderRadius: BorderRadius.circular(14),
                  onChanged: (v) => setState(() => _query = v),
                ),
                const SizedBox(height: 10),
                HoshiGlassSegment<int>(
                  pal: pal,
                  value: _tab,
                  options: [
                    (0, '世界职业名局 (${ctrl.proClassics.length})'),
                    (1, '我的对局 (${ctrl.savedGames.length})'),
                  ],
                  onChanged: (v) => setState(() => _tab = v),
                ),
              ],
            ),
          ),
        ),
        if (filtered.isEmpty)
          SliverToBoxAdapter(
            child: HoshiEmptyCard(
              pal: pal,
              icon: _tab == 0 ? CupertinoIcons.search : CupertinoIcons.doc_text,
              title: _tab == 0 ? '未找到匹配名局' : '暂无已保存棋局',
              subtitle: _tab == 0
                  ? '试试搜索「花月」「寒星」「中山」「中村」'
                  : '完成对局后会自动归档，或点右上角按钮保存当前棋局',
            ),
          )
        else
          SliverPadding(
            padding: EdgeInsets.fromLTRB(16, 2, 16, botPad + 114),
            sliver: SliverList.separated(
              itemCount: filtered.length > 80 ? 80 : filtered.length,
              separatorBuilder: (_, _) => const SizedBox(height: 9),
              itemBuilder: (context, idx) => _buildGameCard(context, pal, filtered[idx]),
            ),
          ),
      ],
    );
  }

  Widget _buildGameCard(BuildContext context, HoshiPalette pal, ProClassicGame g) {
    final isBlackWin = g.winner == kBlack;
    final badgeCol = g.winner == 0 ? pal.secondaryLabel : (isBlackWin ? pal.accent : pal.orange);
    final badgeText = g.winner == 0 ? '和棋' : (isBlackWin ? '黑胜' : '白胜');

    return HoshiPressScale(
      onTap: () => widget.ctrl.loadGameForReplay(g),
      child: Container(
        padding: const EdgeInsets.all(14),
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
            Container(
              width: 42,
              height: 42,
              decoration: ShapeDecoration(
                color: badgeCol.withValues(alpha: 0.16),
                shape: HoshiRadii.squircle(
                  12,
                  side: BorderSide(color: badgeCol.withValues(alpha: 0.35), width: 0.8),
                ),
              ),
              alignment: Alignment.center,
              child: Text(
                badgeText,
                style: HoshiType.caption1(badgeCol, weight: FontWeight.w700),
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '${g.blackName} vs ${g.whiteName}',
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: HoshiType.subhead(pal.label, weight: FontWeight.w600),
                  ),
                  const SizedBox(height: 3),
                  Row(
                    children: [
                      if (g.openingName.isNotEmpty) ...[
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 1.5),
                          decoration: ShapeDecoration(
                            color: pal.accentSoft,
                            shape: const StadiumBorder(),
                          ),
                          child: Text(
                            g.openingName,
                            style: HoshiType.caption2(pal.accent, weight: FontWeight.w600)
                                .copyWith(fontSize: 10),
                          ),
                        ),
                        const SizedBox(width: 6),
                      ],
                      Expanded(
                        child: Text(
                          '共 ${g.moves.length} 手 · ${g.year} · ${g.tournament}',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: HoshiType.caption2(pal.secondaryLabel, weight: FontWeight.w400),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            const SizedBox(width: 6),
            if (g.isUserSaved)
              GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTap: () => _confirmDeleteGame(context, g),
                child: Padding(
                  padding: const EdgeInsets.all(8),
                  child: Icon(CupertinoIcons.trash, size: 17, color: pal.red),
                ),
              )
            else
              Icon(CupertinoIcons.play_circle_fill, size: 24, color: pal.accent),
          ],
        ),
      ),
    );
  }
}
