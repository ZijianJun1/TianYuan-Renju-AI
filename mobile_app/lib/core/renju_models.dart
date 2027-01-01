import 'package:cupertino_ui/cupertino_ui.dart';

const int kBoardN = 15;
const int kBoardCells = 225;
const int kEmpty = 0;
const int kBlack = 1;
const int kWhite = 2;
const String kColChars = 'ABCDEFGHIJKLMNO';

String coordToStr(int r, int c) {
  if (r < 0 || r >= kBoardN || c < 0 || c >= kBoardN) return '-';
  return '${kColChars[c]}${kBoardN - r}';
}

String forbiddenLabel(int type) {
  switch (type) {
    case 1:
      return '长连禁手';
    case 2:
      return '四四禁手';
    case 3:
      return '三三禁手';
    default:
      return '';
  }
}

String statusLabel(int code) {
  switch (code) {
    case 1:
      return '一击制胜';
    case 2:
      return '白方逼禁绝杀';
    case 3:
      return 'VCF 连续冲四绝杀';
    case 4:
      return 'df-pn VCT 追杀';
    case 5:
      return '胜势压制';
    case 6:
      return '顽强防守';
    case 7:
      return '职业开局库命中';
    default:
      return '神经深度推演';
  }
}

enum BoardMaterial {
  kaya('本榧金木', '日本传统金黄木纹'),
  walnut('胡桃深木', '沉稳暖褐暗夜木质'),
  jade('青瓷玉石', '温润宋瓷浅青釉色'),
  graphite('欧泊石墨', '极简磨砂炭黑');

  final String title;
  final String subtitle;
  const BoardMaterial(this.title, this.subtitle);

  Color get bgTop {
    switch (this) {
      case BoardMaterial.kaya:
        return const Color(0xFFE7BD6F);
      case BoardMaterial.walnut:
        return const Color(0xFF7B573C);
      case BoardMaterial.jade:
        return const Color(0xFFBFD4CA);
      case BoardMaterial.graphite:
        return const Color(0xFF2B2E36);
    }
  }

  Color get bgBottom {
    switch (this) {
      case BoardMaterial.kaya:
        return const Color(0xFFD5A04C);
      case BoardMaterial.walnut:
        return const Color(0xFF5D3E28);
      case BoardMaterial.jade:
        return const Color(0xFF9EB9AC);
      case BoardMaterial.graphite:
        return const Color(0xFF1D1F26);
    }
  }

  Color get lineColor {
    switch (this) {
      case BoardMaterial.kaya:
        return const Color(0xCC3B2610);
      case BoardMaterial.walnut:
        return const Color(0xB8211208);
      case BoardMaterial.jade:
        return const Color(0xB5253E36);
      case BoardMaterial.graphite:
        return const Color(0x66D6DEEC);
    }
  }

  Color get coordColor {
    switch (this) {
      case BoardMaterial.kaya:
        return const Color(0xB84A2F12);
      case BoardMaterial.walnut:
        return const Color(0xC2EAD7C3);
      case BoardMaterial.jade:
        return const Color(0xB8253E36);
      case BoardMaterial.graphite:
        return const Color(0x99B4BDD0);
    }
  }

  Color get borderRim {
    switch (this) {
      case BoardMaterial.kaya:
        return const Color(0x55FFF2D2);
      case BoardMaterial.walnut:
        return const Color(0x38FFD8B2);
      case BoardMaterial.jade:
        return const Color(0x55FFFFFF);
      case BoardMaterial.graphite:
        return const Color(0x36FFFFFF);
    }
  }
}

enum GameMode { pvp, pvai, aivai }

enum RuleMode {
  rifStandard('RIF 国际连珠', '黑方三三/四四/长连禁手 · 首手天元'),
  freestyle('自由无禁手', '黑白均无禁手 · 任意位置落子');

  final String title;
  final String subtitle;
  const RuleMode(this.title, this.subtitle);

  bool get isRenju => this == RuleMode.rifStandard;
}

enum AiLevel {
  grandmaster('天元宗师', '7.0 巅峰', 'StarDome-v7 13.7M + 原生 DAG-MCTS + 32层 df-pn 追杀'),
  master('大师深算', '7.0 推荐', 'StarDome-v7 多层树搜索 + 24层 VCF 战术校验 · 响应快'),
  proHuman('职业九段 · 拟人流', '拟人名局', '16 万局 RIFDB 职业棋谱精调 · 冠军飞刀棋风'),
  cppFast('ApexNNUE 7.0', 'C++20 极速', '88K 四向增量 NNUE + 40层 df-pn VCT · 极速低功耗'),
  standard('标准竞技', '攻守均衡', '中速深算 + 14层 VCF · 适合进阶实战练习'),
  casual('轻松休闲', '入门友好', '轻度深算 + 适度随机变化 · 适合轻松对弈');

  final String title;
  final String badge;
  final String subtitle;
  const AiLevel(this.title, this.badge, this.subtitle);

  String get engineKey {
    switch (this) {
      case AiLevel.grandmaster:
        return 'grandmaster';
      case AiLevel.master:
        return 'master';
      case AiLevel.proHuman:
        return 'pro_human';
      case AiLevel.cppFast:
        return 'cpp_fast';
      case AiLevel.standard:
        return 'standard';
      case AiLevel.casual:
        return 'casual';
    }
  }
}

enum PlayStyle {
  sharp('锐利强攻', 1),
  balanced('均衡大师', 0),
  solid('沉稳控盘', 2);

  final String title;
  final int code;
  const PlayStyle(this.title, this.code);
}

enum PlacementMode {
  confirm('防误触确认', '先点选定位准星，再次确认落子'),
  instant('一触即落', '点击棋盘交叉点立即落子');

  final String title;
  final String subtitle;
  const PlacementMode(this.title, this.subtitle);
}

class MoveRecord {
  final int r;
  final int c;
  final int color;
  final double evalBlack;

  const MoveRecord({
    required this.r,
    required this.c,
    required this.color,
    this.evalBlack = 0.52,
  });

  String get coord => coordToStr(r, c);

  Map<String, dynamic> toJson() => {
        'r': r,
        'c': c,
        'color': color,
        'evalBlack': evalBlack,
      };

  factory MoveRecord.fromJson(Map<String, dynamic> j) => MoveRecord(
        r: (j['r'] as num).toInt(),
        c: (j['c'] as num).toInt(),
        color: (j['color'] as num).toInt(),
        evalBlack: ((j['evalBlack'] as num?) ?? 0.52).toDouble(),
      );
}

class CandidateMove {
  final int r;
  final int c;
  final double winProb;
  final double policyPrior;
  final double threatOwn;
  final List<(int, int)> pv;

  const CandidateMove({
    required this.r,
    required this.c,
    required this.winProb,
    required this.policyPrior,
    required this.threatOwn,
    this.pv = const [],
  });

  factory CandidateMove.fromJson(Map<String, dynamic> j) {
    final pvList = <(int, int)>[];
    final rawPv = j['pv'];
    if (rawPv is List) {
      for (final item in rawPv) {
        if (item is List && item.length >= 2) {
          pvList.add(((item[0] as num).toInt(), (item[1] as num).toInt()));
        }
      }
    }
    return CandidateMove(
      r: (j['r'] as num).toInt(),
      c: (j['c'] as num).toInt(),
      winProb: ((j['winProb'] as num?) ?? 0.5).toDouble(),
      policyPrior: ((j['policyPrior'] as num?) ?? 0.0).toDouble(),
      threatOwn: ((j['threatOwn'] as num?) ?? 0.0).toDouble(),
      pv: pvList,
    );
  }
}

class ForbiddenSegment {
  final int r1;
  final int c1;
  final int r2;
  final int c2;
  final int kind; // 1=overline, 2=four, 3=live3

  const ForbiddenSegment(this.r1, this.c1, this.r2, this.c2, this.kind);
}

class ForbiddenDetail {
  final int r;
  final int c;
  final int type;
  final List<ForbiddenSegment> segments;

  const ForbiddenDetail({
    required this.r,
    required this.c,
    required this.type,
    required this.segments,
  });

  String get title => '${coordToStr(r, c)} · ${forbiddenLabel(type)}';
}

class SearchResult {
  final int bestR;
  final int bestC;
  final double blackWinProb;
  final double wdlBlack;
  final double wdlDraw;
  final double wdlWhite;
  final bool bookHit;
  final int depthReached;
  final int nodes;
  final int elapsedMs;
  final int statusCode;
  final String backend;
  final List<(int, int)> pv;
  final List<CandidateMove> candidates;

  const SearchResult({
    required this.bestR,
    required this.bestC,
    required this.blackWinProb,
    required this.wdlBlack,
    required this.wdlDraw,
    required this.wdlWhite,
    required this.bookHit,
    required this.depthReached,
    required this.nodes,
    required this.elapsedMs,
    required this.statusCode,
    this.backend = '',
    this.pv = const [],
    this.candidates = const [],
  });

  factory SearchResult.fromJson(Map<String, dynamic> j) {
    final pvList = <(int, int)>[];
    final rawPv = j['pv'];
    if (rawPv is List) {
      for (final item in rawPv) {
        if (item is List && item.length >= 2) {
          pvList.add(((item[0] as num).toInt(), (item[1] as num).toInt()));
        }
      }
    }
    final cands = <CandidateMove>[];
    final rawC = j['candidates'];
    if (rawC is List) {
      for (final item in rawC) {
        if (item is Map<String, dynamic>) {
          cands.add(CandidateMove.fromJson(item));
        }
      }
    }
    return SearchResult(
      bestR: ((j['bestR'] as num?) ?? -1).toInt(),
      bestC: ((j['bestC'] as num?) ?? -1).toInt(),
      blackWinProb: ((j['blackWinProb'] as num?) ?? 0.5).toDouble().clamp(0.01, 0.99),
      wdlBlack: ((j['wdlBlack'] as num?) ?? 0.48).toDouble().clamp(0.0, 1.0),
      wdlDraw: ((j['wdlDraw'] as num?) ?? 0.04).toDouble().clamp(0.0, 1.0),
      wdlWhite: ((j['wdlWhite'] as num?) ?? 0.48).toDouble().clamp(0.0, 1.0),
      bookHit: j['bookHit'] == true,
      depthReached: ((j['depthReached'] as num?) ?? 1).toInt(),
      nodes: ((j['nodes'] as num?) ?? 1).toInt(),
      elapsedMs: ((j['elapsedMs'] as num?) ?? 1).toInt(),
      statusCode: ((j['statusCode'] as num?) ?? 0).toInt(),
      backend: (j['backend'] as String?) ?? '',
      pv: pvList,
      candidates: cands,
    );
  }
}

class RifOpening {
  final String code;
  final String name;
  final String type; // 直止 | 斜止
  final (int, int) w2Offset; // (dx, dy) from H8
  final (int, int) b3Offset;
  final String note;
  final String tendency; // black | balanced | white

  const RifOpening({
    required this.code,
    required this.name,
    required this.type,
    required this.w2Offset,
    required this.b3Offset,
    required this.note,
    required this.tendency,
  });

  List<MoveRecord> toOpeningMoves() => [
        const MoveRecord(r: 7, c: 7, color: kBlack, evalBlack: 0.54),
        MoveRecord(r: 7 - w2Offset.$2, c: 7 + w2Offset.$1, color: kWhite, evalBlack: 0.52),
        MoveRecord(r: 7 - b3Offset.$2, c: 7 + b3Offset.$1, color: kBlack, evalBlack: 0.54),
      ];
}

const List<RifOpening> kRifOpenings = [
  RifOpening(code: 'D1', name: '寒星', type: '直止', w2Offset: (0, 1), b3Offset: (0, 2), note: 'RIF 传统黑优', tendency: 'black'),
  RifOpening(code: 'D2', name: '溪月', type: '直止', w2Offset: (0, 1), b3Offset: (1, 2), note: '攻守激烈黑优', tendency: 'black'),
  RifOpening(code: 'D3', name: '疏星', type: '直止', w2Offset: (0, 1), b3Offset: (2, 2), note: '大赛均衡名局', tendency: 'balanced'),
  RifOpening(code: 'D4', name: '花月', type: '直止', w2Offset: (0, 1), b3Offset: (1, 1), note: '黑棋最强主攻', tendency: 'black'),
  RifOpening(code: 'D5', name: '残月', type: '直止', w2Offset: (0, 1), b3Offset: (2, 1), note: '黑方积极主动', tendency: 'black'),
  RifOpening(code: 'D6', name: '雨月', type: '直止', w2Offset: (0, 1), b3Offset: (1, 0), note: '与云月同型黑强', tendency: 'black'),
  RifOpening(code: 'D7', name: '金星', type: '直止', w2Offset: (0, 1), b3Offset: (2, 0), note: '黑方强攻定式', tendency: 'black'),
  RifOpening(code: 'D8', name: '松月', type: '直止', w2Offset: (0, 1), b3Offset: (0, -1), note: '黑方稳步推进', tendency: 'balanced'),
  RifOpening(code: 'D9', name: '丘月', type: '直止', w2Offset: (0, 1), b3Offset: (1, -1), note: '变化细腻黑稍优', tendency: 'balanced'),
  RifOpening(code: 'D10', name: '新月', type: '直止', w2Offset: (0, 1), b3Offset: (2, -1), note: '黑方外势宽广', tendency: 'black'),
  RifOpening(code: 'D11', name: '瑞星', type: '直止', w2Offset: (0, 1), b3Offset: (0, -2), note: 'RIF 经典平衡局', tendency: 'balanced'),
  RifOpening(code: 'D12', name: '山月', type: '直止', w2Offset: (0, 1), b3Offset: (1, -2), note: '黑方厚实占优', tendency: 'black'),
  RifOpening(code: 'D13', name: '游星', type: '直止', w2Offset: (0, 1), b3Offset: (2, -2), note: '白方反客为主', tendency: 'white'),
  RifOpening(code: 'I1', name: '长星', type: '斜止', w2Offset: (1, 1), b3Offset: (2, 2), note: '局势平稳白稍好', tendency: 'white'),
  RifOpening(code: 'I2', name: '峡月', type: '斜止', w2Offset: (1, 1), b3Offset: (2, 1), note: '黑方锋利攻势', tendency: 'black'),
  RifOpening(code: 'I3', name: '恒星', type: '斜止', w2Offset: (1, 1), b3Offset: (2, 0), note: '黑方强力杀局', tendency: 'black'),
  RifOpening(code: 'I4', name: '水月', type: '斜止', w2Offset: (1, 1), b3Offset: (2, -1), note: '黑方双线压制', tendency: 'black'),
  RifOpening(code: 'I5', name: '流星', type: '斜止', w2Offset: (1, 1), b3Offset: (2, -2), note: '开阔均衡白好下', tendency: 'white'),
  RifOpening(code: 'I6', name: '云月', type: '斜止', w2Offset: (1, 1), b3Offset: (1, 0), note: '与雨月同型黑强', tendency: 'black'),
  RifOpening(code: 'I7', name: '浦月', type: '斜止', w2Offset: (1, 1), b3Offset: (1, -1), note: '与花月并称必胜', tendency: 'black'),
  RifOpening(code: 'I8', name: '岚月', type: '斜止', w2Offset: (1, 1), b3Offset: (1, -2), note: '黑方凌厉外势', tendency: 'black'),
  RifOpening(code: 'I9', name: '银月', type: '斜止', w2Offset: (1, 1), b3Offset: (0, -1), note: '黑方连接紧密', tendency: 'black'),
  RifOpening(code: 'I10', name: '明星', type: '斜止', w2Offset: (1, 1), b3Offset: (0, -2), note: '黑方攻杀主动', tendency: 'black'),
  RifOpening(code: 'I11', name: '斜月', type: '斜止', w2Offset: (1, 1), b3Offset: (-1, -1), note: '职业高频平衡局', tendency: 'balanced'),
  RifOpening(code: 'I12', name: '名月', type: '斜止', w2Offset: (1, 1), b3Offset: (-1, -2), note: '黑方远程呼应', tendency: 'black'),
  RifOpening(code: 'I13', name: '彗星', type: '斜止', w2Offset: (1, 1), b3Offset: (-2, -2), note: '斜止白方优势局', tendency: 'white'),
];

class ForbiddenDemoSpec {
  final String key;
  final String title;
  final String subtitle;
  final String toastMsg;
  final (int, int) focusPoint;
  final List<(int, int, int)> stones;

  const ForbiddenDemoSpec({
    required this.key,
    required this.title,
    required this.subtitle,
    required this.toastMsg,
    required this.focusPoint,
    required this.stones,
  });
}

const List<ForbiddenDemoSpec> kForbiddenDemos = [
  ForbiddenDemoSpec(
    key: 'double3',
    title: '三三禁手',
    subtitle: '黑一子同时形成两个及以上真活三',
    toastMsg: '【三三禁手】点击中心红叉 H8，红光实时透视两条真活三棋筋',
    focusPoint: (7, 7),
    stones: [(7, 6, 1), (2, 2, 2), (7, 8, 1), (2, 3, 2), (6, 7, 1), (2, 4, 2), (8, 7, 1), (12, 12, 2)],
  ),
  ForbiddenDemoSpec(
    key: 'double4',
    title: '单线四四禁手',
    subtitle: '一子在同一直线同时形成双冲四',
    toastMsg: '【单线四四禁手】H8 同时构成左右两个独立冲四，点击查看红光区段',
    focusPoint: (7, 7),
    stones: [(7, 4, 1), (3, 3, 2), (7, 6, 1), (3, 4, 2), (7, 8, 1), (3, 5, 2), (7, 10, 1), (12, 12, 2)],
  ),
  ForbiddenDemoSpec(
    key: 'overline_five',
    title: '长连 vs 五连优先',
    subtitle: '六连判负，但精确五连可豁免胜出',
    toastMsg: '【长连 vs 五连优先】I8 为 6 子长连禁点，J5 精确五连合法获胜',
    focusPoint: (7, 8),
    stones: [
      (7, 5, 1), (2, 2, 2), (7, 6, 1), (2, 3, 2), (7, 7, 1), (2, 4, 2),
      (7, 9, 1), (2, 11, 2), (7, 10, 1), (13, 2, 2),
      (10, 5, 1), (13, 3, 2), (10, 6, 1), (13, 4, 2), (10, 7, 1), (13, 11, 2),
      (10, 8, 1), (13, 12, 2), (9, 9, 1), (1, 1, 2), (11, 9, 1), (1, 2, 2),
    ],
  ),
  ForbiddenDemoSpec(
    key: 'false3',
    title: 'RIF 9.3 以禁解禁',
    subtitle: '活三必经点为禁点时自动降级为假活三',
    toastMsg: '【RIF 9.3 以禁解禁】H8 横向成活四必经点 J8 是四四禁点，故 H8 合法！',
    focusPoint: (7, 9),
    stones: [
      (7, 6, 1), (7, 4, 2), (7, 8, 1), (2, 2, 2),
      (6, 7, 1), (2, 3, 2), (8, 7, 1), (2, 4, 2),
      (5, 9, 1), (12, 2, 2), (6, 9, 1), (12, 3, 2), (8, 9, 1), (12, 4, 2),
    ],
  ),
];

class ProClassicGame {
  final String id;
  final String title;
  final String blackName;
  final String whiteName;
  final String tournament;
  final int year;
  final String openingCode;
  final String openingName;
  final int winner; // 1=black, 2=white, 0=draw
  final String resultText;
  final int avgElo;
  final bool isUserSaved;
  final List<MoveRecord> moves;

  const ProClassicGame({
    required this.id,
    required this.title,
    required this.blackName,
    required this.whiteName,
    required this.tournament,
    required this.year,
    required this.openingCode,
    required this.openingName,
    required this.winner,
    required this.resultText,
    required this.avgElo,
    this.isUserSaved = false,
    required this.moves,
  });

  factory ProClassicGame.fromJson(Map<String, dynamic> j, {bool userSaved = false}) {
    final mv = <MoveRecord>[];
    final raw = j['moves'];
    if (raw is List) {
      for (final m in raw) {
        if (m is Map<String, dynamic>) {
          mv.add(MoveRecord.fromJson(m));
        }
      }
    }
    return ProClassicGame(
      id: (j['rifId'] ?? j['id'] ?? '').toString(),
      title: (j['title'] ?? '').toString(),
      blackName: (j['blackName'] ?? '黑方').toString(),
      whiteName: (j['whiteName'] ?? '白方').toString(),
      tournament: (j['tournament'] ?? '').toString(),
      year: ((j['year'] as num?) ?? 2025).toInt(),
      openingCode: (j['openingCode'] ?? '').toString(),
      openingName: (j['openingName'] ?? '自由定式').toString(),
      winner: ((j['winner'] as num?) ?? 0).toInt(),
      resultText: (j['resultText'] ?? '').toString(),
      avgElo: ((j['avgElo'] as num?) ?? 2000).toInt(),
      isUserSaved: userSaved,
      moves: mv,
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'title': title,
        'blackName': blackName,
        'whiteName': whiteName,
        'tournament': tournament,
        'year': year,
        'openingCode': openingCode,
        'openingName': openingName,
        'winner': winner,
        'resultText': resultText,
        'avgElo': avgElo,
        'moves': moves.map((m) => m.toJson()).toList(),
      };
}
