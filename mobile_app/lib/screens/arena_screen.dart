import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/services.dart';
import '../core/renju_controller.dart';
import '../core/renju_models.dart';
import '../theme/hoshi_theme.dart';
import '../widgets/ios/ios_glass.dart';
import '../widgets/ios/ios_group.dart';
import '../widgets/ios/ios_press_scale.dart';
import '../widgets/ios/ios_sheet.dart';
import '../widgets/renju_board_widget.dart';
import '../widgets/tianyuan_emblem.dart';

class ArenaScreen extends StatelessWidget {
  final RenjuController ctrl;
  const ArenaScreen({super.key, required this.ctrl});

  @override
  Widget build(BuildContext context) {
    final pal = ctrl.palette;
    final mq = MediaQuery.of(context);
    final topPad = mq.padding.top;
    final botPad = mq.padding.bottom;
    final screenW = mq.size.width;
    final screenH = mq.size.height;
    final compact = screenW < 385;
    final hPad = compact ? 12.0 : 16.0;
    // Adapt board size gently on shorter/wider screens so controls & dock always fit harmoniously
    final maxBoardW = (screenH - topPad - botPad - 340).clamp(270.0, screenW - hPad * 2);

    return Stack(
      children: [
        CustomScrollView(
          physics: const BouncingScrollPhysics(parent: AlwaysScrollableScrollPhysics()),
          slivers: [
            SliverToBoxAdapter(
              child: Padding(
                padding: EdgeInsets.fromLTRB(hPad, topPad + 12, hPad, botPad + 114),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    // 1. Refined Minimalist Header
                    _buildTopHeader(context, pal),
                    const SizedBox(height: 11),

                    // 2. Direct Inline Mode Switcher (双人 / 人机 / AI 斗蛐蛐)
                    HoshiGlassSegment<GameMode>(
                      pal: pal,
                      dense: true,
                      value: ctrl.gameMode,
                      options: const [
                        (GameMode.pvp, '双人对弈'),
                        (GameMode.pvai, '人机对弈'),
                        (GameMode.aivai, 'AI 斗蛐蛐'),
                      ],
                      onChanged: (m) => ctrl.setGameMode(m),
                    ),
                    const SizedBox(height: 9),

                    // 3. Interactive Dual Player Cards (Direct Black/White side toggle & AI matchup picker!)
                    _buildPlayerCards(context, pal, compact: compact),
                    const SizedBox(height: 8),

                    // 4. Opening Badge + Live WDL Advantage Bar
                    _buildWdlStrip(pal),
                    const SizedBox(height: 9),

                    // 5. Tactile 15x15 Renju Board (auto-fitted to all aspect ratios)
                    Center(
                      child: ConstrainedBox(
                        constraints: BoxConstraints(maxWidth: maxBoardW),
                        child: RenjuBoardWidget(
                          pal: pal,
                          material: ctrl.boardMaterial,
                          grid: ctrl.grid,
                          moves: ctrl.moves,
                          viewStep: ctrl.viewStep,
                          turn: ctrl.turn,
                          forbiddenMap: ctrl.forbiddenMap,
                          showMoveNums: ctrl.showMoveNums,
                          showForbidden: ctrl.showForbidden,
                          showHeatmap: ctrl.showHeatmap,
                          renjuActive: ctrl.ruleMode.isRenju,
                          pendingCell: ctrl.pendingCell,
                          forbiddenDetail: ctrl.activeForbiddenDetail,
                          candidates: ctrl.aiCandidates,
                          activeCandidate: ctrl.hoveredCandidate,
                          winLine: ctrl.winLine,
                          onCellTap: ctrl.onBoardTap,
                        ),
                      ),
                    ),
                    const SizedBox(height: 9),

                    // 6. Context Strip: Anti-Misclick Confirm OR AI Battle Controls OR Replay Scrubber OR Live Status
                    _buildContextStrip(pal),
                    const SizedBox(height: 10),

                    // 7. Five-Action Tactile Control Bar
                    _buildActionBar(context, pal),
                  ],
                ),
              ),
            ),
          ],
        ),

        // Victory Frosted Glass Dialog Overlay
        if (ctrl.showVictorySheet)
          Positioned.fill(
            child: _buildVictoryOverlay(context, pal),
          ),
      ],
    );
  }

  Widget _buildTopHeader(BuildContext context, HoshiPalette pal) {
    final is12m = ctrl.bridge.neural12mReady;
    final pLabel = ctrl.bridge.paramCount >= 1000000
        ? '${(ctrl.bridge.paramCount / 1000000.0).toStringAsFixed(1)}M'
        : '13.7M';
    final badgeText = switch (ctrl.gameMode) {
      GameMode.pvp => ctrl.ruleMode.isRenju ? 'RIF 禁手' : '自由规则',
      GameMode.pvai => is12m ? '$pLabel · ${ctrl.bridge.engineElo}' : 'C++20 · ${ctrl.bridge.engineElo}',
      GameMode.aivai => '双引擎对抗',
    };
    final badgeCol = ctrl.gameMode == GameMode.pvp
        ? pal.accent
        : (is12m ? pal.green : pal.accent);

    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: [
        const TianYuanEmblem(size: 38),
        const SizedBox(width: 11),
        Expanded(
          child: Row(
            children: [
              Text(
                '天元连珠',
                style: HoshiType.title2(pal.label).copyWith(fontSize: 22),
              ),
              const SizedBox(width: 8),
              Flexible(
                child: HoshiStatusPill(
                  text: badgeText,
                  color: badgeCol,
                  liveDot: ctrl.aiThinking,
                  compact: true,
                ),
              ),
            ],
          ),
        ),
        const SizedBox(width: 8),
        HoshiGlassActionGroup(
          pal: pal,
          height: 36,
          actions: [
            HoshiGlassActionSpec(
              icon: CupertinoIcons.slider_horizontal_3,
              onTap: () => _openMatchConfigSheet(context),
            ),
            HoshiGlassActionSpec(
              icon: CupertinoIcons.square_arrow_down,
              onTap: ctrl.saveCurrentGameManually,
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildPlayerCards(BuildContext context, HoshiPalette pal, {bool compact = false}) {
    final blackActive = !ctrl.gameOver && ctrl.turn == kBlack;
    final whiteActive = !ctrl.gameOver && ctrl.turn == kWhite;

    final String blackName;
    final String blackSub;
    final String whiteName;
    final String whiteSub;
    final bool blackSelectedBadge;
    final bool whiteSelectedBadge;

    switch (ctrl.gameMode) {
      case GameMode.pvp:
        blackName = '黑方玩家';
        blackSub = ctrl.ruleMode.isRenju ? '先手 · 禁手' : '先手无禁';
        whiteName = '白方玩家';
        whiteSub = ctrl.ruleMode.isRenju ? '后手抓禁' : '后手无禁';
        blackSelectedBadge = false;
        whiteSelectedBadge = false;
      case GameMode.pvai:
        final humanIsBlack = ctrl.humanColor == kBlack;
        blackName = humanIsBlack ? '我方执黑' : ctrl.aiLevel.title;
        blackSub = humanIsBlack ? '点右侧换白' : '点此换我方';
        whiteName = !humanIsBlack ? '我方执白' : ctrl.aiLevel.title;
        whiteSub = !humanIsBlack ? '点左侧换黑' : '点此换我方';
        blackSelectedBadge = humanIsBlack;
        whiteSelectedBadge = !humanIsBlack;
      case GameMode.aivai:
        blackName = ctrl.blackAiLevel.title;
        blackSub = '黑方 AI · 换将';
        whiteName = ctrl.whiteAiLevel.title;
        whiteSub = '白方 AI · 换将';
        blackSelectedBadge = false;
        whiteSelectedBadge = false;
    }

    final stoneSize = compact ? 21.0 : 24.0;

    Widget card({
      required bool isBlack,
      required String name,
      required String sub,
      required String clock,
      required bool active,
      required bool isHumanPicked,
      required VoidCallback? onTap,
    }) {
      return Expanded(
        child: HoshiPressScale(
          pressedScale: onTap != null ? 0.97 : 1.0,
          onTap: onTap,
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 220),
            padding: EdgeInsets.symmetric(horizontal: compact ? 8.5 : 11, vertical: 8),
            decoration: ShapeDecoration(
              color: pal.dark ? pal.surface : pal.surfaceElevated,
              shape: HoshiRadii.squircle(
                16,
                side: BorderSide(
                  color: active
                      ? pal.accent
                      : (pal.dark ? const Color(0x1EFFFFFF) : const Color(0x14000000)),
                  width: active ? 1.4 : 0.65,
                ),
              ),
            ),
            child: Row(
              children: [
                Stack(
                  clipBehavior: Clip.none,
                  children: [
                    Container(
                      width: stoneSize,
                      height: stoneSize,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        gradient: isBlack
                            ? const RadialGradient(
                                center: Alignment(-0.3, -0.35),
                                colors: [Color(0xFF565B66), Color(0xFF0E1015)],
                              )
                            : const RadialGradient(
                                center: Alignment(-0.3, -0.35),
                                colors: [Color(0xFFFFFFFF), Color(0xFFC8CCD6)],
                              ),
                        border: Border.all(
                          color: isBlack ? const Color(0x40FFFFFF) : const Color(0x30000000),
                          width: 0.7,
                        ),
                      ),
                    ),
                    if (isHumanPicked)
                      Positioned(
                        right: -3,
                        bottom: -3,
                        child: Container(
                          width: 13,
                          height: 13,
                          decoration: BoxDecoration(
                            color: pal.accent,
                            shape: BoxShape.circle,
                            border: Border.all(color: pal.surface, width: 1.4),
                          ),
                          child: const Icon(
                            CupertinoIcons.checkmark,
                            size: 8,
                            color: Color(0xFFFFFFFF),
                          ),
                        ),
                      ),
                  ],
                ),
                SizedBox(width: compact ? 6 : 8),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        name,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: HoshiType.footnote(pal.label, weight: FontWeight.w600)
                            .copyWith(fontSize: compact ? 12.5 : 13),
                      ),
                      Text(
                        sub,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: HoshiType.caption2(
                          isHumanPicked ? pal.accent : pal.secondaryLabel,
                          weight: FontWeight.w400,
                        ).copyWith(fontSize: compact ? 9.5 : 10),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 4),
                Container(
                  padding: EdgeInsets.symmetric(horizontal: compact ? 5.5 : 7, vertical: 3),
                  decoration: ShapeDecoration(
                    color: active ? pal.accentSoft : pal.surfaceSecondary,
                    shape: const StadiumBorder(),
                  ),
                  child: Text(
                    clock,
                    style: HoshiType.caption2(
                      active ? pal.accent : pal.secondaryLabel,
                      weight: FontWeight.w700,
                      tabular: true,
                    ).copyWith(fontSize: compact ? 10 : 11),
                  ),
                ),
              ],
            ),
          ),
        ),
      );
    }

    return Row(
      children: [
        card(
          isBlack: true,
          name: blackName,
          sub: blackSub,
          clock: ctrl.formatClock(ctrl.blackSec),
          active: blackActive,
          isHumanPicked: blackSelectedBadge,
          onTap: switch (ctrl.gameMode) {
            GameMode.pvai => () {
                HapticFeedback.selectionClick();
                ctrl.selectHumanSide(kBlack);
              },
            GameMode.aivai => () => _pickSideAiSheet(context, isBlack: true),
            GameMode.pvp => null,
          },
        ),
        const SizedBox(width: 8),
        card(
          isBlack: false,
          name: whiteName,
          sub: whiteSub,
          clock: ctrl.formatClock(ctrl.whiteSec),
          active: whiteActive,
          isHumanPicked: whiteSelectedBadge,
          onTap: switch (ctrl.gameMode) {
            GameMode.pvai => () {
                HapticFeedback.selectionClick();
                ctrl.selectHumanSide(kWhite);
              },
            GameMode.aivai => () => _pickSideAiSheet(context, isBlack: false),
            GameMode.pvp => null,
          },
        ),
      ],
    );
  }

  Future<void> _pickSideAiSheet(BuildContext context, {required bool isBlack}) async {
    HapticFeedback.selectionClick();
    final pal = ctrl.palette;
    final cur = isBlack ? ctrl.blackAiLevel : ctrl.whiteAiLevel;
    await showCupertinoModalPopup<void>(
      context: context,
      builder: (ctx) => CupertinoActionSheet(
        title: Text(
          isBlack ? '选择执黑 AI 引擎' : '选择执白 AI 引擎',
          style: HoshiType.footnote(pal.secondaryLabel, weight: FontWeight.w600),
        ),
        actions: AiLevel.values.map((lvl) {
          final sel = lvl == cur;
          return CupertinoActionSheetAction(
            onPressed: () {
              Navigator.of(ctx).pop();
              if (isBlack) {
                ctrl.setBlackAiLevel(lvl);
              } else {
                ctrl.setWhiteAiLevel(lvl);
              }
            },
            child: Text(
              sel ? '✓ ${lvl.title}（${lvl.badge}）' : '${lvl.title}（${lvl.badge}）',
              style: HoshiType.callout(
                sel ? pal.accent : pal.label,
                weight: sel ? FontWeight.w600 : FontWeight.w400,
              ),
            ),
          );
        }).toList(),
        cancelButton: CupertinoActionSheetAction(
          onPressed: () => Navigator.of(ctx).pop(),
          child: Text(
            '取消',
            style: HoshiType.callout(pal.accent, weight: FontWeight.w600),
          ),
        ),
      ),
    );
  }

  Widget _buildWdlStrip(HoshiPalette pal) {
    final bPct = (ctrl.wdlBlack * 100).round();
    final dPct = (ctrl.wdlDraw * 100).round();
    final wPct = (100 - bPct - dPct).clamp(0, 100);
    return Container(
      padding: const EdgeInsets.fromLTRB(12, 7, 12, 8),
      decoration: ShapeDecoration(
        color: pal.dark ? pal.surface : pal.surfaceElevated,
        shape: HoshiRadii.squircle(
          14,
          side: BorderSide(
            color: pal.dark ? const Color(0x18FFFFFF) : const Color(0x12000000),
            width: 0.6,
          ),
        ),
      ),
      child: Column(
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Flexible(
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                  decoration: ShapeDecoration(
                    color: pal.accentSoft,
                    shape: const StadiumBorder(),
                  ),
                  child: Text(
                    ctrl.openingTitle,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: HoshiType.caption2(pal.accent, weight: FontWeight.w600).copyWith(fontSize: 10.5),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              Text(
                '黑 $bPct% · 和 $dPct% · 白 $wPct% · 第 ${ctrl.viewStep} 手',
                maxLines: 1,
                style: HoshiType.caption2(pal.secondaryLabel, weight: FontWeight.w600, tabular: true)
                    .copyWith(fontSize: 10.5),
              ),
            ],
          ),
          const SizedBox(height: 6),
          ClipRRect(
            borderRadius: BorderRadius.circular(999),
            child: SizedBox(
              height: 5,
              child: Row(
                children: [
                  Expanded(
                    flex: bPct.clamp(2, 96),
                    child: Container(color: pal.accent),
                  ),
                  if (dPct > 0)
                    Expanded(
                      flex: dPct.clamp(1, 20),
                      child: Container(color: pal.tertiaryLabel),
                    ),
                  Expanded(
                    flex: wPct.clamp(2, 96),
                    child: Container(
                      color: pal.dark ? const Color(0xFFE5E5EA) : const Color(0xFFD1D1D6),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildContextStrip(HoshiPalette pal) {
    // Mode A: Anti-misclick floating confirmation bar
    if (ctrl.pendingCell != null) {
      final (pr, pc) = ctrl.pendingCell!;
      final coord = coordToStr(pr, pc);
      return Row(
        children: [
          HoshiSecondaryButton(
            pal: pal,
            label: '取消',
            compact: true,
            tint: pal.secondaryLabel,
            onPressed: ctrl.cancelPendingMove,
          ),
          const SizedBox(width: 10),
          Expanded(
            child: HoshiPrimaryButton(
              pal: pal,
              label: '确认落子 $coord',
              icon: CupertinoIcons.checkmark_circle_fill,
              compact: true,
              onPressed: ctrl.confirmPendingMove,
            ),
          ),
        ],
      );
    }

    // Mode B: Interactive Replay Scrubber
    if (ctrl.isReplaying && ctrl.moves.isNotEmpty) {
      return HoshiLiquidGlass(
        pal: pal,
        radius: 16,
        variant: HoshiGlassVariant.surface,
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
        child: Row(
          children: [
            HoshiPressScale(
              onTap: () => ctrl.jumpToStep(ctrl.viewStep - 1),
              child: Padding(
                padding: const EdgeInsets.all(6),
                child: Icon(CupertinoIcons.backward_end_fill, size: 16, color: pal.label),
              ),
            ),
            Expanded(
              child: CupertinoSlider(
                value: ctrl.viewStep.toDouble(),
                min: 0,
                max: ctrl.moves.length.toDouble(),
                activeColor: pal.accent,
                onChanged: (v) => ctrl.jumpToStep(v.round()),
              ),
            ),
            HoshiPressScale(
              onTap: () => ctrl.jumpToStep(ctrl.viewStep + 1),
              child: Padding(
                padding: const EdgeInsets.all(6),
                child: Icon(CupertinoIcons.forward_end_fill, size: 16, color: pal.label),
              ),
            ),
            const SizedBox(width: 4),
            Text(
              '${ctrl.viewStep}/${ctrl.moves.length}',
              style: HoshiType.caption2(pal.accent, weight: FontWeight.w700, tabular: true),
            ),
          ],
        ),
      );
    }

    // Mode C: AI 斗蛐蛐 Live Battle Controls
    if (ctrl.gameMode == GameMode.aivai) {
      return Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
        decoration: ShapeDecoration(
          color: pal.dark ? pal.surface : pal.surfaceElevated,
          shape: HoshiRadii.squircle(
            14,
            side: BorderSide(
              color: pal.dark ? const Color(0x18FFFFFF) : const Color(0x12000000),
              width: 0.6,
            ),
          ),
        ),
        child: Row(
          children: [
            HoshiPressScale(
              onTap: ctrl.toggleAiBattle,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                decoration: ShapeDecoration(
                  color: ctrl.aiBattleRunning ? pal.orange : pal.accent,
                  shape: const StadiumBorder(),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      ctrl.aiBattleRunning ? CupertinoIcons.pause_fill : CupertinoIcons.play_fill,
                      size: 13,
                      color: const Color(0xFFFFFFFF),
                    ),
                    const SizedBox(width: 4),
                    Text(
                      ctrl.aiBattleRunning ? '暂停' : '开始观战',
                      style: HoshiType.caption2(const Color(0xFFFFFFFF), weight: FontWeight.w700),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(width: 7),
            HoshiPressScale(
              onTap: ctrl.aiThinking ? null : ctrl.stepAiBattleOnce,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                decoration: ShapeDecoration(
                  color: pal.surfaceSecondary,
                  shape: const StadiumBorder(),
                ),
                child: Text(
                  '单步',
                  style: HoshiType.caption2(pal.label, weight: FontWeight.w600),
                ),
              ),
            ),
            const SizedBox(width: 8),
            if (ctrl.aiThinking) ...[
              CupertinoActivityIndicator(radius: 7, color: pal.accent),
              const SizedBox(width: 6),
            ],
            Expanded(
              child: Text(
                ctrl.aiStatusLine,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: HoshiType.caption1(pal.secondaryLabel, weight: FontWeight.w500),
              ),
            ),
          ],
        ),
      );
    }

    // Mode D: Live Status & Placement Mode Pill
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: ShapeDecoration(
        color: pal.dark ? pal.surface : pal.surfaceElevated,
        shape: HoshiRadii.squircle(
          14,
          side: BorderSide(
            color: pal.dark ? const Color(0x18FFFFFF) : const Color(0x12000000),
            width: 0.6,
          ),
        ),
      ),
      child: Row(
        children: [
          if (ctrl.aiThinking)
            Padding(
              padding: const EdgeInsets.only(right: 8),
              child: CupertinoActivityIndicator(radius: 7.5, color: pal.accent),
            )
          else
            Container(
              width: 7,
              height: 7,
              margin: const EdgeInsets.only(right: 8),
              decoration: BoxDecoration(
                color: ctrl.gameOver ? pal.green : pal.accent,
                shape: BoxShape.circle,
              ),
            ),
          Expanded(
            child: Text(
              ctrl.gameOver ? ctrl.winReason : ctrl.aiStatusLine,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: HoshiType.caption1(pal.label, weight: FontWeight.w500),
            ),
          ),
          const SizedBox(width: 8),
          GestureDetector(
            onTap: () {
              HapticFeedback.selectionClick();
              ctrl.setPlacementMode(
                ctrl.placementMode == PlacementMode.confirm
                    ? PlacementMode.instant
                    : PlacementMode.confirm,
              );
            },
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
              decoration: ShapeDecoration(
                color: pal.surfaceSecondary,
                shape: const StadiumBorder(),
              ),
              child: Text(
                ctrl.placementMode == PlacementMode.confirm ? '防误触' : '一触即落',
                style: HoshiType.caption2(pal.secondaryLabel, weight: FontWeight.w600).copyWith(fontSize: 10.5),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildActionBar(BuildContext context, HoshiPalette pal) {
    Widget btn({
      required IconData icon,
      required String label,
      required VoidCallback onTap,
      bool active = false,
      bool primary = false,
    }) {
      final fg = primary
          ? pal.onAccent
          : (active ? pal.accent : pal.label);
      return Expanded(
        child: HoshiPressScale(
          pressedScale: 0.94,
          onTap: onTap,
          child: Container(
            height: 46,
            decoration: ShapeDecoration(
              color: primary
                  ? pal.accent
                  : (active
                      ? pal.accentSoft
                      : (pal.dark ? pal.surface : pal.surfaceElevated)),
              shape: HoshiRadii.squircle(
                14,
                side: BorderSide(
                  color: primary
                      ? pal.accent
                      : (active
                          ? pal.accent.withValues(alpha: 0.42)
                          : (pal.dark ? const Color(0x1CFFFFFF) : const Color(0x12000000))),
                  width: 0.75,
                ),
              ),
            ),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Icon(icon, size: 17, color: fg),
                const SizedBox(height: 2),
                Text(
                  label,
                  style: HoshiType.caption2(fg, weight: FontWeight.w600).copyWith(fontSize: 10.5),
                ),
              ],
            ),
          ),
        ),
      );
    }

    return Row(
      children: [
        btn(
          icon: CupertinoIcons.refresh,
          label: '新局',
          primary: true,
          onTap: () => ctrl.startNewGame(),
        ),
        const SizedBox(width: 7),
        btn(
          icon: CupertinoIcons.arrow_uturn_left,
          label: '悔棋',
          onTap: ctrl.undoMove,
        ),
        const SizedBox(width: 7),
        btn(
          icon: CupertinoIcons.sparkles,
          label: '支招',
          onTap: ctrl.requestHint,
        ),
        const SizedBox(width: 7),
        btn(
          icon: CupertinoIcons.chart_bar_alt_fill,
          label: '胜率',
          active: ctrl.showHeatmap,
          onTap: ctrl.toggleHeatmap,
        ),
        const SizedBox(width: 7),
        btn(
          icon: CupertinoIcons.xmark_shield,
          label: '禁手',
          active: ctrl.showForbidden,
          onTap: ctrl.toggleForbidden,
        ),
      ],
    );
  }

  Widget _buildVictoryOverlay(BuildContext context, HoshiPalette pal) {
    final title = ctrl.winner == kBlack
        ? '黑方获胜'
        : (ctrl.winner == kWhite ? '白方获胜' : '本局和棋');
    return Container(
      color: const Color(0xFF000000).withValues(alpha: 0.48),
      alignment: Alignment.center,
      padding: const EdgeInsets.symmetric(horizontal: 28),
      child: HoshiLiquidGlass(
        pal: pal,
        radius: 28,
        blurSigma: 28,
        padding: const EdgeInsets.fromLTRB(22, 24, 22, 20),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 56,
              height: 56,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: pal.green.withValues(alpha: 0.18),
                border: Border.all(color: pal.green.withValues(alpha: 0.55), width: 1.4),
              ),
              child: Icon(CupertinoIcons.rosette, size: 30, color: pal.green),
            ),
            const SizedBox(height: 12),
            Text(title, style: HoshiType.title2(pal.label)),
            const SizedBox(height: 6),
            Text(
              '${ctrl.winReason} · 共 ${ctrl.moves.length} 手',
              textAlign: TextAlign.center,
              style: HoshiType.footnote(pal.secondaryLabel),
            ),
            const SizedBox(height: 18),
            Row(
              children: [
                Expanded(
                  child: HoshiSecondaryButton(
                    pal: pal,
                    label: '留盘复盘',
                    compact: true,
                    onPressed: ctrl.dismissVictorySheet,
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: HoshiPrimaryButton(
                    pal: pal,
                    label: '再来一局',
                    compact: true,
                    onPressed: () => ctrl.startNewGame(),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  /// Rock-solid consistent-height Modal Sheet (78% viewport height across all 3 modes — zero height jump!)
  void _openMatchConfigSheet(BuildContext context) {
    showHoshiSheet(
      context: context,
      pal: ctrl.palette,
      expandHeight: true,
      maxHeightFraction: 0.78,
      builder: (ctx) {
        return AnimatedBuilder(
          animation: ctrl,
          builder: (_, _) {
            final pal = ctrl.palette;
            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                HoshiSheetHeader(
                  pal: pal,
                  title: '对局与引擎配置',
                  trailingLabel: '开新局',
                  onTrailing: () {
                    Navigator.of(ctx).pop();
                    ctrl.startNewGame();
                  },
                ),
                Padding(
                  padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
                  child: HoshiGlassSegment<GameMode>(
                    pal: pal,
                    value: ctrl.gameMode,
                    options: const [
                      (GameMode.pvp, '双人同屏'),
                      (GameMode.pvai, '人机对弈'),
                      (GameMode.aivai, 'AI 斗蛐蛐'),
                    ],
                    onChanged: (m) => ctrl.setGameMode(m),
                  ),
                ),
                Expanded(
                  child: AnimatedSwitcher(
                    duration: const Duration(milliseconds: 220),
                    switchInCurve: Curves.easeOutCubic,
                    switchOutCurve: Curves.easeInCubic,
                    layoutBuilder: (currentChild, previousChildren) => Stack(
                      alignment: Alignment.topCenter,
                      children: [
                        ...previousChildren,
                        ?currentChild,
                      ],
                    ),
                    child: SingleChildScrollView(
                      key: ValueKey(ctrl.gameMode),
                      physics: const BouncingScrollPhysics(),
                      padding: const EdgeInsets.only(bottom: 28),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          if (ctrl.gameMode == GameMode.pvai) ...[
                            HoshiSectionHeader(pal: pal, title: '执子与思考节奏'),
                            Padding(
                              padding: const EdgeInsets.symmetric(horizontal: 16),
                              child: Row(
                                children: [
                                  Expanded(
                                    child: HoshiGlassSegment<int>(
                                      pal: pal,
                                      dense: true,
                                      value: ctrl.humanColor,
                                      options: const [(kBlack, '执黑先手'), (kWhite, '执白后手')],
                                      onChanged: (c) => ctrl.selectHumanSide(c),
                                    ),
                                  ),
                                  const SizedBox(width: 8),
                                  Expanded(
                                    child: HoshiGlassSegment<int>(
                                      pal: pal,
                                      dense: true,
                                      value: ctrl.thinkPaceIdx,
                                      options: const [(0, '快捷'), (1, '标准'), (2, '深算')],
                                      onChanged: ctrl.setThinkPace,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            HoshiSectionHeader(pal: pal, title: 'AI 引擎档位（6 档棋风）'),
                            _buildAiLevelGroup(pal, ctrl.aiLevel, ctrl.setAiLevel),
                          ] else if (ctrl.gameMode == GameMode.aivai) ...[
                            HoshiSectionHeader(pal: pal, title: '思考节奏'),
                            Padding(
                              padding: const EdgeInsets.symmetric(horizontal: 16),
                              child: HoshiGlassSegment<int>(
                                pal: pal,
                                dense: true,
                                value: ctrl.thinkPaceIdx,
                                options: const [(0, '快捷'), (1, '标准'), (2, '深算')],
                                onChanged: ctrl.setThinkPace,
                              ),
                            ),
                            HoshiSectionHeader(pal: pal, title: '执黑 AI 引擎'),
                            _buildAiLevelGroup(pal, ctrl.blackAiLevel, ctrl.setBlackAiLevel),
                            HoshiSectionHeader(pal: pal, title: '执白 AI 引擎'),
                            _buildAiLevelGroup(pal, ctrl.whiteAiLevel, ctrl.setWhiteAiLevel),
                          ] else ...[
                            // Rich dual-player options so PvP view feels complete & balanced
                            HoshiSectionHeader(pal: pal, title: '快速开局模板'),
                            Padding(
                              padding: const EdgeInsets.symmetric(horizontal: 16),
                              child: Row(
                                children: [
                                  for (final item in const [
                                    (null, '空白棋盘'),
                                    ('D4', 'D4 花月'),
                                    ('D1', 'D1 寒星'),
                                    ('I4', 'I4 蒲月'),
                                  ]) ...[
                                    Expanded(
                                      child: HoshiPressScale(
                                        onTap: () {
                                          Navigator.of(ctx).pop();
                                          ctrl.startNewGame(openingCode: item.$1);
                                        },
                                        child: Container(
                                          padding: const EdgeInsets.symmetric(vertical: 10),
                                          decoration: ShapeDecoration(
                                            color: pal.dark ? pal.surface : pal.surfaceElevated,
                                            shape: HoshiRadii.squircle(
                                              14,
                                              side: BorderSide(color: pal.separator, width: 0.6),
                                            ),
                                          ),
                                          alignment: Alignment.center,
                                          child: Text(
                                            item.$2,
                                            style: HoshiType.caption1(pal.label, weight: FontWeight.w600),
                                          ),
                                        ),
                                      ),
                                    ),
                                    if (item.$1 != 'I4') const SizedBox(width: 7),
                                  ],
                                ],
                              ),
                            ),
                            HoshiSectionHeader(pal: pal, title: '落子方式'),
                            HoshiInsetGroup(
                              pal: pal,
                              dividerIndent: 16,
                              children: PlacementMode.values.map((pm) {
                                final sel = ctrl.placementMode == pm;
                                return HoshiGroupRow(
                                  pal: pal,
                                  title: pm.title,
                                  subtitle: pm.subtitle,
                                  trailing: sel
                                      ? Icon(CupertinoIcons.checkmark, size: 17, color: pal.accent)
                                      : null,
                                  onTap: () => ctrl.setPlacementMode(pm),
                                );
                              }).toList(),
                            ),
                          ],

                          // Shared across all 3 modes: Clock Limit + Rules
                          HoshiSectionHeader(pal: pal, title: '单方赛会计时'),
                          Padding(
                            padding: const EdgeInsets.symmetric(horizontal: 16),
                            child: HoshiGlassSegment<int>(
                              pal: pal,
                              dense: true,
                              value: ctrl.clockInitialSec,
                              options: const [(0, '不限时'), (600, '10 分钟'), (900, '15 分钟')],
                              onChanged: ctrl.setClockLimit,
                            ),
                          ),
                          HoshiSectionHeader(pal: pal, title: '规则协议'),
                          HoshiInsetGroup(
                            pal: pal,
                            dividerIndent: 16,
                            children: [
                              HoshiGroupRow(
                                pal: pal,
                                title: RuleMode.rifStandard.title,
                                subtitle: RuleMode.rifStandard.subtitle,
                                trailing: ctrl.ruleMode == RuleMode.rifStandard
                                    ? Icon(CupertinoIcons.checkmark, size: 17, color: pal.accent)
                                    : null,
                                onTap: () => ctrl.setRuleMode(RuleMode.rifStandard),
                              ),
                              HoshiGroupRow(
                                pal: pal,
                                title: RuleMode.freestyle.title,
                                subtitle: RuleMode.freestyle.subtitle,
                                trailing: ctrl.ruleMode == RuleMode.freestyle
                                    ? Icon(CupertinoIcons.checkmark, size: 17, color: pal.accent)
                                    : null,
                                onTap: () => ctrl.setRuleMode(RuleMode.freestyle),
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            );
          },
        );
      },
    );
  }

  Widget _buildAiLevelGroup(HoshiPalette pal, AiLevel current, ValueChanged<AiLevel> onSelect) {
    return HoshiInsetGroup(
      pal: pal,
      dividerIndent: 16,
      children: AiLevel.values.map((lvl) {
        final sel = current == lvl;
        return HoshiGroupRow(
          pal: pal,
          title: lvl.title,
          subtitle: lvl.subtitle,
          trailing: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              HoshiStatusPill(
                text: lvl.badge,
                color: sel ? pal.accent : pal.secondaryLabel,
                compact: true,
              ),
              if (sel) ...[
                const SizedBox(width: 6),
                Icon(CupertinoIcons.checkmark, size: 16, color: pal.accent),
              ],
            ],
          ),
          onTap: () => onSelect(lvl),
        );
      }).toList(),
    );
  }
}
