import 'dart:async';
import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';
import '../theme/hoshi_theme.dart';
import 'renju_engine_bridge.dart';
import 'renju_models.dart';

class RenjuController extends ChangeNotifier {
  final RenjuEngineBridge bridge = RenjuEngineBridge();

  // Navigation & Theme (Authentic iOS 26 Liquid Glass)
  int currentTab = 0; // 0=对弈, 1=棋谱, 2=开局, 3=设置
  HoshiSceneTheme sceneTheme = HoshiSceneTheme.opal;
  bool darkMode = true;
  BoardMaterial boardMaterial = BoardMaterial.kaya;

  HoshiPalette? _animatedPalette;
  HoshiPalette get targetPalette => HoshiPalette.resolve(sceneTheme, darkMode);
  HoshiPalette get palette => _animatedPalette ?? targetPalette;

  void updateAnimatedPalette(HoshiPalette pal) {
    _animatedPalette = pal;
  }

  // Match Configuration — defaults to clean empty 2-player board on launch
  GameMode gameMode = GameMode.pvp;
  RuleMode ruleMode = RuleMode.rifStandard;
  AiLevel aiLevel = AiLevel.master;
  AiLevel blackAiLevel = AiLevel.grandmaster;
  AiLevel whiteAiLevel = AiLevel.proHuman;
  bool aiBattleRunning = false;
  PlayStyle playStyle = PlayStyle.sharp;
  PlacementMode placementMode = PlacementMode.confirm;
  int humanColor = kBlack; // 1=Black, 2=White
  bool showMoveNums = true;
  bool showForbidden = true;
  bool showHeatmap = true;
  bool soundEnabled = true;
  bool hapticsEnabled = true;
  int thinkPaceIdx = 1; // 0=快捷, 1=标准, 2=深度
  int clockInitialSec = 600; // 0=不限时, 600=10分钟, 900=15分钟

  // Live Board State
  Uint8List grid = Uint8List(kBoardCells);
  Uint8List forbiddenMap = Uint8List(kBoardCells);
  List<MoveRecord> moves = [];
  int viewStep = 0;
  int turn = kBlack;
  bool gameOver = false;
  int winner = 0;
  String winReason = '';
  List<(int, int)> winLine = [];
  bool showVictorySheet = false;

  // Interactive Touch Confirm & Overlays
  (int, int)? pendingCell;
  ForbiddenDetail? activeForbiddenDetail;
  List<CandidateMove> aiCandidates = [];
  CandidateMove? hoveredCandidate;
  bool aiThinking = false;
  String aiStatusLine = '双人对弈 · 请黑方首手落子天元 H8';
  String openingTitle = '空白棋盘 · 首手天元 H8';
  double wdlBlack = 0.50;
  double wdlDraw = 0.04;
  double wdlWhite = 0.46;
  int _aiReqSeq = 0;

  // Clocks
  int blackSec = 600;
  int whiteSec = 600;
  Timer? _clockTimer;

  // Library (300 World Pro Classics + User Saved Games)
  List<ProClassicGame> proClassics = [];
  List<ProClassicGame> savedGames = [];
  String? activeReplayTitle;

  // Dynamic Island Floating Toast
  String? bannerMessage;
  bool bannerIsError = false;
  Timer? _bannerTimer;

  bool get isReplaying => viewStep < moves.length || activeReplayTitle != null;
  int get effectiveTurn => (viewStep % 2 == 0) ? kBlack : kWhite;

  Future<void> init() async {
    await _loadPrefs();
    unawaited(_loadProClassics());
    await bridge.init();
    _startClock();
    // Cold start: calm empty 2-player board ready for immediate play
    await startNewGame(silent: true);
    notifyListeners();
  }

  Future<void> _loadPrefs() async {
    try {
      final sp = await SharedPreferences.getInstance();
      final ti = sp.getInt('sceneTheme') ?? 0;
      sceneTheme = HoshiSceneTheme.values[ti.clamp(0, HoshiSceneTheme.values.length - 1)];
      darkMode = sp.getBool('darkMode') ?? true;
      final bm = sp.getInt('boardMaterial') ?? 0;
      boardMaterial = BoardMaterial.values[bm.clamp(0, BoardMaterial.values.length - 1)];
      final al = sp.getInt('aiLevel') ?? 1;
      aiLevel = AiLevel.values[al.clamp(0, AiLevel.values.length - 1)];
      final pm = sp.getInt('placementMode') ?? 0;
      placementMode = PlacementMode.values[pm.clamp(0, PlacementMode.values.length - 1)];
      showMoveNums = sp.getBool('showMoveNums') ?? true;
      showForbidden = sp.getBool('showForbidden') ?? true;
      showHeatmap = sp.getBool('showHeatmap') ?? true;
      soundEnabled = sp.getBool('soundEnabled') ?? true;
      hapticsEnabled = sp.getBool('hapticsEnabled') ?? true;

      final savedRaw = sp.getString('savedGamesV1');
      if (savedRaw != null && savedRaw.isNotEmpty) {
        final list = jsonDecode(savedRaw) as List;
        savedGames = list
            .whereType<Map<String, dynamic>>()
            .map((e) => ProClassicGame.fromJson(e, userSaved: true))
            .toList();
      }
    } catch (_) {}
  }

  Future<void> _savePrefs() async {
    try {
      final sp = await SharedPreferences.getInstance();
      await sp.setInt('sceneTheme', sceneTheme.index);
      await sp.setBool('darkMode', darkMode);
      await sp.setInt('boardMaterial', boardMaterial.index);
      await sp.setInt('aiLevel', aiLevel.index);
      await sp.setInt('placementMode', placementMode.index);
      await sp.setBool('showMoveNums', showMoveNums);
      await sp.setBool('showForbidden', showForbidden);
      await sp.setBool('showHeatmap', showHeatmap);
      await sp.setBool('soundEnabled', soundEnabled);
      await sp.setBool('hapticsEnabled', hapticsEnabled);
    } catch (_) {}
  }

  Future<void> _loadProClassics() async {
    try {
      final raw = await rootBundle.loadString('assets/data/pro_classics_300.json');
      final list = jsonDecode(raw) as List;
      proClassics = list
          .whereType<Map<String, dynamic>>()
          .map((e) => ProClassicGame.fromJson(e))
          .toList();
      notifyListeners();
    } catch (_) {}
  }

  void _startClock() {
    _clockTimer?.cancel();
    _clockTimer = Timer.periodic(const Duration(seconds: 1), (_) {
      if (gameOver || isReplaying || moves.isEmpty || clockInitialSec <= 0) return;
      if (turn == kBlack && blackSec > 0) {
        blackSec--;
      } else if (turn == kWhite && whiteSec > 0) {
        whiteSec--;
      }
      notifyListeners();
    });
  }

  void setTab(int idx) {
    if (currentTab == idx) return;
    currentTab = idx;
    notifyListeners();
  }

  void setSceneTheme(HoshiSceneTheme t) {
    sceneTheme = t;
    _savePrefs();
    notifyListeners();
  }

  void setDarkMode(bool v) {
    darkMode = v;
    _savePrefs();
    notifyListeners();
  }

  void setBoardMaterial(BoardMaterial m) {
    boardMaterial = m;
    _savePrefs();
    notifyListeners();
  }

  void setAiLevel(AiLevel l) {
    aiLevel = l;
    _savePrefs();
    notifyListeners();
  }

  void setBlackAiLevel(AiLevel l) {
    blackAiLevel = l;
    notifyListeners();
  }

  void setWhiteAiLevel(AiLevel l) {
    whiteAiLevel = l;
    notifyListeners();
  }

  void setClockLimit(int sec) {
    clockInitialSec = sec;
    if (moves.isEmpty) {
      blackSec = sec;
      whiteSec = sec;
    }
    notifyListeners();
  }

  void setPlayStyle(PlayStyle s) {
    playStyle = s;
    notifyListeners();
  }

  Future<void> setGameMode(GameMode m) async {
    if (gameMode == m) return;
    _aiReqSeq++;
    aiThinking = false;
    aiBattleRunning = false;
    gameMode = m;
    _refreshIdleStatusLine();
    notifyListeners();
    unawaited(bridge.requestStop());
    if (m == GameMode.pvai && !gameOver && !isReplaying && turn != humanColor && moves.isNotEmpty) {
      unawaited(_triggerAiMove());
    }
  }

  Future<void> selectHumanSide(int color) async {
    if (gameMode == GameMode.pvai && humanColor == color) return;
    _aiReqSeq++;
    aiThinking = false;
    aiBattleRunning = false;
    gameMode = GameMode.pvai;
    humanColor = color;
    _refreshIdleStatusLine();
    notifyListeners();
    unawaited(bridge.requestStop());
    if (!gameOver && !isReplaying && turn != humanColor) {
      unawaited(_triggerAiMove());
    }
  }

  Future<void> toggleAiBattle() async {
    if (gameMode != GameMode.aivai) {
      await setGameMode(GameMode.aivai);
    }
    if (gameOver) {
      await startNewGame(silent: true);
    }
    if (aiBattleRunning) {
      aiBattleRunning = false;
      _aiReqSeq++;
      await bridge.requestStop();
      aiThinking = false;
      aiStatusLine = 'AI 斗蛐蛐已暂停 · 可继续或单步观战';
      notifyListeners();
      return;
    }
    aiBattleRunning = true;
    notifyListeners();
    unawaited(_triggerAiMove());
  }

  Future<void> stepAiBattleOnce() async {
    if (aiThinking || gameOver) return;
    aiBattleRunning = false;
    unawaited(_triggerAiMove());
  }

  void _refreshIdleStatusLine() {
    if (gameOver) {
      aiStatusLine = winReason;
      return;
    }
    final side = turn == kBlack ? '黑方' : '白方';
    switch (gameMode) {
      case GameMode.pvp:
        aiStatusLine = moves.isEmpty && ruleMode.isRenju
            ? '双人对弈 · 请黑方首手落子天元 H8'
            : '双人对弈 · 轮到$side落子';
      case GameMode.pvai:
        aiStatusLine = turn == humanColor
            ? (moves.isEmpty && ruleMode.isRenju ? '人机对弈 · 请你首手落子天元 H8' : '人机对弈 · 轮到你($side)落子')
            : '${aiLevel.title} 待机中';
      case GameMode.aivai:
        aiStatusLine = aiBattleRunning
            ? '${(turn == kBlack ? blackAiLevel : whiteAiLevel).title} 推演中…'
            : 'AI 斗蛐蛐 · 点击「开始观战」自动对弈';
    }
  }

  void setRuleMode(RuleMode r) {
    ruleMode = r;
    _refreshForbidden();
    notifyListeners();
  }

  void setHumanColor(int c) {
    humanColor = c;
    notifyListeners();
  }

  void setPlacementMode(PlacementMode p) {
    placementMode = p;
    pendingCell = null;
    _savePrefs();
    notifyListeners();
  }

  void setThinkPace(int idx) {
    thinkPaceIdx = idx.clamp(0, 2);
    notifyListeners();
  }

  void toggleMoveNums() {
    showMoveNums = !showMoveNums;
    _savePrefs();
    notifyListeners();
  }

  void toggleForbidden() {
    showForbidden = !showForbidden;
    if (!showForbidden) activeForbiddenDetail = null;
    _savePrefs();
    notifyListeners();
  }

  void toggleHeatmap() {
    showHeatmap = !showHeatmap;
    if (!showHeatmap) hoveredCandidate = null;
    _savePrefs();
    notifyListeners();
    showBanner(
      showHeatmap ? '已开启 AI 选点胜率图（点「支招」查看候选落点）' : '已隐藏棋盘 AI 选点胜率图',
      seconds: 2,
    );
  }

  void toggleSound() {
    soundEnabled = !soundEnabled;
    _savePrefs();
    notifyListeners();
  }

  void toggleHaptics() {
    hapticsEnabled = !hapticsEnabled;
    _savePrefs();
    notifyListeners();
  }

  void showBanner(String msg, {bool isError = false, int seconds = 3}) {
    bannerMessage = msg;
    bannerIsError = isError;
    _bannerTimer?.cancel();
    _bannerTimer = Timer(Duration(seconds: seconds), clearBanner);
    notifyListeners();
  }

  void clearBanner() {
    bannerMessage = null;
    notifyListeners();
  }

  void dismissVictorySheet() {
    showVictorySheet = false;
    notifyListeners();
  }

  Future<void> startNewGame({String? openingCode, bool silent = false}) async {
    _aiReqSeq++;
    await bridge.requestStop();
    aiThinking = false;
    aiBattleRunning = false;
    moves = [];
    grid = Uint8List(kBoardCells);
    forbiddenMap = Uint8List(kBoardCells);
    viewStep = 0;
    turn = kBlack;
    gameOver = false;
    winner = 0;
    winReason = '';
    winLine = [];
    showVictorySheet = false;
    pendingCell = null;
    activeForbiddenDetail = null;
    aiCandidates = [];
    hoveredCandidate = null;
    activeReplayTitle = null;
    blackSec = clockInitialSec;
    whiteSec = clockInitialSec;
    wdlBlack = 0.50;
    wdlDraw = 0.04;
    wdlWhite = 0.46;

    if (openingCode != null && openingCode.isNotEmpty) {
      final op = kRifOpenings.where((e) => e.code == openingCode).firstOrNull;
      if (op != null) {
        moves = op.toOpeningMoves();
        for (final m in moves) {
          grid[m.r * kBoardN + m.c] = m.color;
        }
        viewStep = moves.length;
        turn = kWhite;
        openingTitle = '${op.code} ${op.name}局 (${op.type})';
      }
    } else {
      openingTitle = ruleMode.isRenju ? '空白棋盘 · 首手天元 H8' : '空白棋盘 · 自由落子';
    }

    _refreshIdleStatusLine();
    await _refreshForbidden();
    notifyListeners();

    if (!silent) {
      showBanner('新对局已就绪 · $openingTitle', seconds: 2);
    }

    // Only auto-start AI move if in PvAI and it is AI's turn (e.g. player picked White or loaded a 3-move opening)
    if (gameMode == GameMode.pvai && turn != humanColor && !gameOver) {
      unawaited(_triggerAiMove());
    }
  }

  Future<void> loadForbiddenDemo(ForbiddenDemoSpec spec) async {
    _aiReqSeq++;
    await bridge.requestStop();
    aiThinking = false;
    gameMode = GameMode.pvp;
    ruleMode = RuleMode.rifStandard;
    showForbidden = true;
    moves = spec.stones.map((s) => MoveRecord(r: s.$1, c: s.$2, color: s.$3)).toList();
    grid = Uint8List(kBoardCells);
    for (final m in moves) {
      grid[m.r * kBoardN + m.c] = m.color;
    }
    viewStep = moves.length;
    turn = kBlack;
    gameOver = false;
    winner = 0;
    winReason = '';
    winLine = [];
    showVictorySheet = false;
    pendingCell = null;
    aiCandidates = [];
    hoveredCandidate = null;
    activeReplayTitle = null;
    openingTitle = '禁手实验室 · ${spec.title}';
    wdlBlack = 0.50;
    wdlDraw = 0.04;
    wdlWhite = 0.46;
    aiStatusLine = '禁手实验室 · ${spec.title} · 点击红叉透视棋筋';
    await _refreshForbidden();
    // Auto-highlight the focal forbidden point's crimson X-Ray beams!
    final det = await bridge.getForbiddenDetail(grid, spec.focusPoint.$1, spec.focusPoint.$2);
    activeForbiddenDetail = det;
    currentTab = 0;
    notifyListeners();
    showBanner(spec.toastMsg, seconds: 4);
  }

  Future<void> loadGameForReplay(ProClassicGame game) async {
    _aiReqSeq++;
    await bridge.requestStop();
    aiThinking = false;
    gameMode = GameMode.pvp;
    ruleMode = RuleMode.rifStandard;
    moves = List<MoveRecord>.from(game.moves);
    activeReplayTitle = game.title.isNotEmpty ? game.title : '${game.blackName} vs ${game.whiteName}';
    openingTitle = game.openingName.isNotEmpty ? game.openingName : '职业名局复盘';
    gameOver = false;
    winner = 0;
    winReason = '';
    winLine = [];
    showVictorySheet = false;
    pendingCell = null;
    activeForbiddenDetail = null;
    aiCandidates = [];
    hoveredCandidate = null;
    await jumpToStep(moves.length);
    currentTab = 0;
    notifyListeners();
    showBanner('已载入复盘（共 ${moves.length} 手），拖动滑块可逐手观赏', seconds: 3);
  }

  Future<void> jumpToStep(int step) async {
    final s = step.clamp(0, moves.length);
    viewStep = s;
    grid = Uint8List(kBoardCells);
    for (int i = 0; i < s; i++) {
      final m = moves[i];
      grid[m.r * kBoardN + m.c] = m.color;
    }
    turn = (s % 2 == 0) ? kBlack : kWhite;
    pendingCell = null;
    activeForbiddenDetail = null;
    winLine = [];
    if (s > 0 && s == moves.length) {
      final last = moves.last;
      final (won, line) = await bridge.checkWin(grid, last.r, last.c, last.color, ruleMode.isRenju);
      if (won) winLine = line;
    }
    await _refreshForbidden();
    notifyListeners();
  }

  Future<void> onBoardTap(int r, int c) async {
    if (aiThinking) return;
    if (r < 0 || r >= kBoardN || c < 0 || c >= kBoardN) return;

    // If tapping a candidate bubble when heatmap is showing, show its PV preview first (or tap again to play!)
    if (showHeatmap && aiCandidates.isNotEmpty) {
      final hitCand = aiCandidates.where((e) => e.r == r && e.c == c).firstOrNull;
      if (hitCand != null && hoveredCandidate != hitCand && placementMode == PlacementMode.confirm) {
        hoveredCandidate = hitCand;
        pendingCell = (r, c);
        if (hapticsEnabled) HapticFeedback.selectionClick();
        notifyListeners();
        return;
      }
    }

    if (grid[r * kBoardN + c] != kEmpty) {
      pendingCell = null;
      notifyListeners();
      return;
    }

    // If replaying mid-game, allow resuming; block manual taps during AI turn or active AI battle
    if (gameOver && viewStep == moves.length) return;
    if (gameMode == GameMode.aivai && activeReplayTitle == null) return;
    if (gameMode == GameMode.pvai && turn != humanColor && activeReplayTitle == null) return;

    // Check RIF 9.3 Forbidden move (Black only)
    if (ruleMode.isRenju && turn == kBlack && forbiddenMap[r * kBoardN + c] > 0) {
      final det = await bridge.getForbiddenDetail(grid, r, c);
      activeForbiddenDetail = det;
      pendingCell = null;
      if (hapticsEnabled) HapticFeedback.heavyImpact();
      showBanner('${coordToStr(r, c)} 为黑方${forbiddenLabel(forbiddenMap[r * kBoardN + c])}，已透视高亮棋筋', isError: true);
      notifyListeners();
      return;
    }

    // Center first rule in RIF
    if (moves.isEmpty && ruleMode.isRenju && (r != 7 || c != 7)) {
      if (hapticsEnabled) HapticFeedback.mediumImpact();
      showBanner('国际连珠规则：黑方第 1 手须落于天元 H8', isError: true);
      return;
    }

    activeForbiddenDetail = null;

    if (placementMode == PlacementMode.confirm) {
      if (pendingCell == (r, c)) {
        pendingCell = null;
        await commitMove(r, c);
      } else {
        pendingCell = (r, c);
        if (hapticsEnabled) HapticFeedback.selectionClick();
        notifyListeners();
      }
    } else {
      await commitMove(r, c);
    }
  }

  Future<void> confirmPendingMove() async {
    final p = pendingCell;
    if (p == null) return;
    pendingCell = null;
    await commitMove(p.$1, p.$2);
  }

  void cancelPendingMove() {
    if (pendingCell == null) return;
    pendingCell = null;
    hoveredCandidate = null;
    notifyListeners();
  }

  Future<void> commitMove(int r, int c, {bool fromAi = false}) async {
    if (grid[r * kBoardN + c] != kEmpty) return;
    if (viewStep < moves.length) {
      moves = moves.sublist(0, viewStep);
      activeReplayTitle = null;
    }

    final col = turn;
    grid[r * kBoardN + c] = col;
    moves.add(MoveRecord(r: r, c: c, color: col, evalBlack: wdlBlack + 0.5 * wdlDraw));
    viewStep = moves.length;
    aiCandidates = [];
    hoveredCandidate = null;
    activeForbiddenDetail = null;

    if (soundEnabled) {
      unawaited(bridge.playSound(col == kBlack ? 'black' : 'white'));
    }
    if (hapticsEnabled && !fromAi) {
      HapticFeedback.lightImpact();
    }

    if (moves.length == 3) {
      final opIdx = await bridge.identifyOpening(moves);
      if (opIdx >= 0 && opIdx < kRifOpenings.length) {
        final op = kRifOpenings[opIdx];
        openingTitle = '${op.code} ${op.name}局 (${op.type})';
      } else {
        openingTitle = '自由定式展开';
      }
    }

    final (won, line) = await bridge.checkWin(grid, r, c, col, ruleMode.isRenju);
    if (won) {
      gameOver = true;
      aiBattleRunning = false;
      winner = col;
      winLine = line;
      winReason = '${col == kBlack ? "黑方" : "白方"}于 ${coordToStr(r, c)} 连成五子获胜';
      wdlBlack = col == kBlack ? 1.0 : 0.0;
      wdlDraw = 0.0;
      wdlWhite = col == kWhite ? 1.0 : 0.0;
      showVictorySheet = true;
      if (soundEnabled) unawaited(bridge.playSound('win'));
      if (hapticsEnabled) HapticFeedback.heavyImpact();
      await _autoSaveGame();
      notifyListeners();
      return;
    }

    if (moves.length >= kBoardCells) {
      gameOver = true;
      aiBattleRunning = false;
      winner = 0;
      winReason = '满盘和棋';
      showVictorySheet = true;
      notifyListeners();
      return;
    }

    turn = (col == kBlack) ? kWhite : kBlack;
    if (!fromAi) {
      _refreshIdleStatusLine();
    }
    await _refreshForbidden();
    notifyListeners();

    if (!fromAi && gameMode == GameMode.pvai && turn != humanColor && !gameOver) {
      unawaited(_triggerAiMove());
    } else if (fromAi && gameMode == GameMode.aivai && aiBattleRunning && !gameOver) {
      final seq = _aiReqSeq;
      Future<void>.delayed(const Duration(milliseconds: 340), () {
        if (seq == _aiReqSeq && aiBattleRunning && !gameOver && gameMode == GameMode.aivai) {
          unawaited(_triggerAiMove());
        }
      });
    }
  }

  Future<void> _triggerAiMove() async {
    final req = ++_aiReqSeq;
    final activeLevel = gameMode == GameMode.aivai
        ? (turn == kBlack ? blackAiLevel : whiteAiLevel)
        : aiLevel;
    aiThinking = true;
    aiStatusLine = '${activeLevel.title} 思考中…';
    notifyListeners();

    final baseBudget = switch (activeLevel) {
      AiLevel.grandmaster => 1500,
      AiLevel.master => 950,
      AiLevel.proHuman => 950,
      AiLevel.cppFast => 650,
      AiLevel.standard => 550,
      AiLevel.casual => 300,
    };
    final mult = thinkPaceIdx == 0 ? 0.55 : (thinkPaceIdx == 2 ? 1.65 : 1.0);
    final budgetMs = (baseBudget * mult).round();

    final snapGrid = Uint8List.fromList(grid);
    final res = await bridge.search(
      grid: snapGrid,
      moveCount: moves.length,
      color: turn,
      renjuRule: ruleMode.isRenju,
      centerFirst: ruleMode.isRenju,
      level: activeLevel,
      style: playStyle,
      budgetMs: budgetMs,
    );

    if (req != _aiReqSeq) return;
    aiThinking = false;
    wdlBlack = res.wdlBlack;
    wdlDraw = res.wdlDraw;
    wdlWhite = res.wdlWhite;
    final tag = res.bookHit ? '开局库' : 'D${res.depthReached} · ${res.nodes} 节点 · ${(res.elapsedMs / 1000.0).toStringAsFixed(1)}s';
    aiStatusLine = '${activeLevel.title} · ${statusLabel(res.statusCode)} · $tag';

    if (res.bestR >= 0 && res.bestC >= 0 && grid[res.bestR * kBoardN + res.bestC] == kEmpty) {
      await commitMove(res.bestR, res.bestC, fromAi: true);
    } else {
      aiBattleRunning = false;
      notifyListeners();
    }
  }

  Future<void> requestHint() async {
    if (aiThinking || gameOver) return;
    final req = ++_aiReqSeq;
    aiThinking = true;
    aiStatusLine = 'AI 正在为您推演最佳选点与主变…';
    notifyListeners();

    final snapGrid = Uint8List.fromList(grid);
    final res = await bridge.search(
      grid: snapGrid,
      moveCount: viewStep,
      color: turn,
      renjuRule: ruleMode.isRenju,
      centerFirst: ruleMode.isRenju,
      level: aiLevel,
      style: playStyle,
      budgetMs: 950,
    );
    if (req != _aiReqSeq) return;
    aiThinking = false;
    wdlBlack = res.wdlBlack;
    wdlDraw = res.wdlDraw;
    wdlWhite = res.wdlWhite;
    showHeatmap = true;
    aiCandidates = res.candidates;
    if (aiCandidates.isEmpty && res.bestR >= 0) {
      aiCandidates = [
        CandidateMove(
          r: res.bestR,
          c: res.bestC,
          winProb: turn == kBlack ? res.blackWinProb : (1.0 - res.blackWinProb),
          policyPrior: 0.9,
          threatOwn: 0.9,
          pv: res.pv,
        ),
      ];
    }
    hoveredCandidate = aiCandidates.isNotEmpty ? aiCandidates.first : null;
    if (soundEnabled) unawaited(bridge.playSound('chime'));
    if (res.bestR >= 0) {
      final wp = ((turn == kBlack ? res.blackWinProb : 1.0 - res.blackWinProb) * 100).toStringAsFixed(1);
      aiStatusLine = '推荐 ${coordToStr(res.bestR, res.bestC)} · 胜率 $wp%';
      showBanner('AI 支招：推荐落子 ${coordToStr(res.bestR, res.bestC)}（胜率 $wp%），点击热力泡可预览主变', seconds: 3);
    }
    notifyListeners();
  }

  Future<void> undoMove() async {
    if (moves.isEmpty || aiThinking) return;
    _aiReqSeq++;
    await bridge.requestStop();
    final popCount = (gameMode == GameMode.pvai && moves.length >= 2 && !gameOver) ? 2 : 1;
    final target = (moves.length - popCount).clamp(0, moves.length);
    moves = moves.sublist(0, target);
    gameOver = false;
    winner = 0;
    winReason = '';
    winLine = [];
    showVictorySheet = false;
    aiCandidates = [];
    hoveredCandidate = null;
    await jumpToStep(moves.length);
    showBanner('已悔棋至第 ${moves.length} 手', seconds: 2);
  }

  Future<void> saveCurrentGameManually() async {
    if (moves.isEmpty) {
      showBanner('棋盘尚无落子，无法保存', isError: true);
      return;
    }
    await _autoSaveGame(force: true);
    showBanner('已保存当前棋局（共 ${moves.length} 手）至棋谱库', seconds: 2);
  }

  Future<void> _autoSaveGame({bool force = false}) async {
    if (moves.length < 4 && !force) return;
    final now = DateTime.now();
    final id = 'u_${now.millisecondsSinceEpoch}';
    final rec = ProClassicGame(
      id: id,
      title: '$openingTitle · ${moves.length} 手',
      blackName: gameMode == GameMode.pvai
          ? (humanColor == kBlack ? '玩家 (执黑)' : '天元 · ${aiLevel.title}')
          : (gameMode == GameMode.aivai ? '黑AI · ${blackAiLevel.title}' : '黑方玩家'),
      whiteName: gameMode == GameMode.pvai
          ? (humanColor == kWhite ? '玩家 (执白)' : '天元 · ${aiLevel.title}')
          : (gameMode == GameMode.aivai ? '白AI · ${whiteAiLevel.title}' : '白方玩家'),
      tournament: '${now.year}-${now.month.toString().padLeft(2, '0')}-${now.day.toString().padLeft(2, '0')}',
      year: now.year,
      openingCode: openingTitle.split(' ').first,
      openingName: openingTitle,
      winner: winner,
      resultText: winReason.isNotEmpty ? winReason : '对局进行中（${moves.length} 手）',
      avgElo: bridge.engineElo,
      isUserSaved: true,
      moves: List<MoveRecord>.from(moves),
    );
    savedGames.insert(0, rec);
    if (savedGames.length > 50) savedGames = savedGames.sublist(0, 50);
    try {
      final sp = await SharedPreferences.getInstance();
      await sp.setString('savedGamesV1', jsonEncode(savedGames.map((e) => e.toJson()).toList()));
    } catch (_) {}
  }

  Future<void> deleteSavedGame(String id) async {
    savedGames.removeWhere((e) => e.id == id);
    try {
      final sp = await SharedPreferences.getInstance();
      await sp.setString('savedGamesV1', jsonEncode(savedGames.map((e) => e.toJson()).toList()));
    } catch (_) {}
    notifyListeners();
  }

  Future<void> _refreshForbidden() async {
    if (!ruleMode.isRenju) {
      forbiddenMap = Uint8List(kBoardCells);
      return;
    }
    forbiddenMap = await bridge.getAllForbidden(grid);
  }

  String formatClock(int sec) {
    if (clockInitialSec <= 0) return '∞';
    final m = (sec ~/ 60).toString().padLeft(2, '0');
    final s = (sec % 60).toString().padLeft(2, '0');
    return '$m:$s';
  }

  @override
  void dispose() {
    _clockTimer?.cancel();
    _bannerTimer?.cancel();
    super.dispose();
  }
}
