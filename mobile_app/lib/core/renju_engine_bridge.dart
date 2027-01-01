import 'dart:convert';
import 'dart:math' as math;
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;
import 'renju_models.dart';

/// Unified cross-platform Renju AI & RIF 9.3 Engine Bridge:
/// - Android APK (!kIsWeb): Native C++20 NDK librenju_engine.so + 12.6M ONNX Runtime Mobile via MethodChannel
/// - PC Real-Time Phone Preview (kIsWeb): Local preview_server.py HTTP API backed by desktop C++20 + DirectML 12.6M GPU
/// - Offline Pure-Dart fallback if Web preview backend is unreachable
class RenjuEngineBridge {
  static const _channel = MethodChannel('com.tianyuan.renju/engine');

  bool ready = false;
  bool neural12mReady = false;
  String backendName = '正在唤醒 AI 引擎…';
  int bookCount = 0;
  int engineElo = 2322;
  int paramCount = 130042;
  bool _webApiReachable = false;

  Uri _webApi(String path) => Uri.base.resolve(path);

  static String _sanitizeBackendName(String raw, bool is12m) {
    final lower = raw.toLowerCase();
    if (raw.isEmpty ||
        lower.contains('rtx') ||
        lower.contains('gtx') ||
        lower.contains('directml') ||
        lower.contains('nvidia') ||
        lower.contains('amd') ||
        lower.contains('radeon') ||
        lower.contains('pc')) {
      return is12m ? '天元 StarDome-v7 神经引擎' : '天元 C++20 引擎';
    }
    return raw;
  }

  Future<void> init() async {
    if (kIsWeb) {
      try {
        final resp = await http
            .get(_webApi('/api/renju/status'))
            .timeout(const Duration(seconds: 4));
        if (resp.statusCode == 200) {
          final jo = jsonDecode(resp.body) as Map<String, dynamic>;
          _webApiReachable = true;
          ready = true;
          neural12mReady = jo['gpuReady'] == true;
          backendName = _sanitizeBackendName((jo['provider'] as String?) ?? '', neural12mReady);
          bookCount = ((jo['bookCount'] as num?) ?? 20000).toInt();
          engineElo = ((jo['elo'] as num?) ?? 3150).toInt();
          paramCount = ((jo['paramCount'] as num?) ?? 13702085).toInt();
          return;
        }
      } catch (_) {
        _webApiReachable = false;
      }
      ready = true;
      neural12mReady = false;
      backendName = '天元轻量规则引擎';
      bookCount = 26;
      engineElo = 1850;
      paramCount = 0;
      return;
    }

    try {
      final raw = await _channel.invokeMapMethod<String, dynamic>('init');
      if (raw != null) {
        ready = raw['cppReady'] == true;
        neural12mReady = raw['onnxReady'] == true;
        backendName = _sanitizeBackendName((raw['provider'] as String?) ?? '', neural12mReady);
        bookCount = ((raw['bookCount'] as num?) ?? 0).toInt();
        engineElo = ((raw['elo'] as num?) ?? 2322).toInt();
        paramCount = ((raw['paramCount'] as num?) ?? 130042).toInt();
      }
    } catch (_) {
      ready = true;
      backendName = '内置轻量规则引擎';
    }
  }

  Future<void> playSound(String name, {double volume = 0.8}) async {
    if (kIsWeb) {
      if (_webApiReachable) {
        // Trigger low-latency audio or silent fallback on PC preview
        try {
          http
              .post(
                _webApi('/api/renju/sfx'),
                headers: {'Content-Type': 'application/json'},
                body: jsonEncode({'name': name, 'volume': volume}),
              )
              .ignore();
        } catch (_) {}
      }
      return;
    }
    try {
      await _channel.invokeMethod('playSound', {'name': name, 'volume': volume});
    } catch (_) {}
  }

  Future<void> requestStop() async {
    if (!kIsWeb) {
      try {
        await _channel.invokeMethod('requestStop');
      } catch (_) {}
    }
  }

  Future<Uint8List> getAllForbidden(Uint8List grid) async {
    if (kIsWeb) {
      if (_webApiReachable) {
        try {
          final resp = await http
              .post(
                _webApi('/api/renju/forbidden'),
                headers: {'Content-Type': 'application/json'},
                body: jsonEncode({'grid': grid.toList()}),
              )
              .timeout(const Duration(seconds: 3));
          if (resp.statusCode == 200) {
            final jo = jsonDecode(resp.body) as Map<String, dynamic>;
            final list = (jo['map'] as List).map((e) => (e as num).toInt()).toList();
            return Uint8List.fromList(list);
          }
        } catch (_) {}
      }
      return _fallbackForbiddenMap(grid);
    }

    try {
      final res = await _channel.invokeMethod<Uint8List>('getAllForbidden', {'grid': grid});
      if (res != null && res.length == kBoardCells) return res;
    } catch (_) {}
    return _fallbackForbiddenMap(grid);
  }

  Future<ForbiddenDetail?> getForbiddenDetail(Uint8List grid, int r, int c) async {
    if (kIsWeb) {
      if (_webApiReachable) {
        try {
          final resp = await http
              .post(
                _webApi('/api/renju/forbidden_detail'),
                headers: {'Content-Type': 'application/json'},
                body: jsonEncode({'grid': grid.toList(), 'r': r, 'c': c}),
              )
              .timeout(const Duration(seconds: 3));
          if (resp.statusCode == 200) {
            final jo = jsonDecode(resp.body) as Map<String, dynamic>;
            final t = ((jo['type'] as num?) ?? 0).toInt();
            if (t <= 0) return null;
            final segs = <ForbiddenSegment>[];
            for (final s in (jo['segments'] as List? ?? const [])) {
              if (s is Map<String, dynamic>) {
                segs.add(ForbiddenSegment(
                  (s['r1'] as num).toInt(),
                  (s['c1'] as num).toInt(),
                  (s['r2'] as num).toInt(),
                  (s['c2'] as num).toInt(),
                  (s['kind'] as num).toInt(),
                ));
              }
            }
            return ForbiddenDetail(r: r, c: c, type: t, segments: segs);
          }
        } catch (_) {}
      }
      return null;
    }

    try {
      final raw = await _channel.invokeListMethod<int>('getForbiddenDetail', {
        'grid': grid,
        'r': r,
        'c': c,
      });
      if (raw != null && raw.length >= 2 && raw[0] > 0) {
        final type = raw[0];
        final cnt = raw[1];
        final segs = <ForbiddenSegment>[];
        for (int i = 0; i < cnt && (2 + i * 5 + 4) < raw.length; i++) {
          final b = 2 + i * 5;
          segs.add(ForbiddenSegment(raw[b], raw[b + 1], raw[b + 2], raw[b + 3], raw[b + 4]));
        }
        return ForbiddenDetail(r: r, c: c, type: type, segments: segs);
      }
    } catch (_) {}
    return null;
  }

  Future<(bool, List<(int, int)>)> checkWin(
    Uint8List grid,
    int r,
    int c,
    int color,
    bool renjuRule,
  ) async {
    final exactFive = renjuRule && color == kBlack;
    if (kIsWeb) {
      if (_webApiReachable) {
        try {
          final resp = await http
              .post(
                _webApi('/api/renju/win'),
                headers: {'Content-Type': 'application/json'},
                body: jsonEncode({
                  'grid': grid.toList(),
                  'r': r,
                  'c': c,
                  'color': color,
                  'renjuRule': renjuRule,
                  'exactFive': exactFive,
                }),
              )
              .timeout(const Duration(seconds: 2));
          if (resp.statusCode == 200) {
            final jo = jsonDecode(resp.body) as Map<String, dynamic>;
            final won = jo['won'] == true;
            final line = <(int, int)>[];
            for (final pt in (jo['line'] as List? ?? const [])) {
              if (pt is List && pt.length >= 2) {
                line.add(((pt[0] as num).toInt(), (pt[1] as num).toInt()));
              }
            }
            return (won, line);
          }
        } catch (_) {}
      }
      return _fallbackCheckWin(grid, r, c, color, exactFive);
    }

    try {
      final raw = await _channel.invokeListMethod<int>('checkWin', {
        'grid': grid,
        'r': r,
        'c': c,
        'color': color,
        'renjuRule': renjuRule,
        'exactFive': exactFive,
      });
      if (raw != null && raw.length >= 11) {
        final won = raw[0] != 0;
        final line = <(int, int)>[];
        if (won) {
          for (int i = 0; i < 5; i++) {
            line.add((raw[1 + i * 2], raw[2 + i * 2]));
          }
        }
        return (won, line);
      }
    } catch (_) {}
    return _fallbackCheckWin(grid, r, c, color, exactFive);
  }

  Future<int> identifyOpening(List<MoveRecord> moves) async {
    if (moves.length < 3) return -1;
    final rs = moves.take(3).map((m) => m.r).toList();
    final cs = moves.take(3).map((m) => m.c).toList();
    if (kIsWeb) {
      if (_webApiReachable) {
        try {
          final resp = await http
              .post(
                _webApi('/api/renju/opening'),
                headers: {'Content-Type': 'application/json'},
                body: jsonEncode({'rs': rs, 'cs': cs}),
              )
              .timeout(const Duration(seconds: 2));
          if (resp.statusCode == 200) {
            final jo = jsonDecode(resp.body) as Map<String, dynamic>;
            return ((jo['index'] as num?) ?? -1).toInt();
          }
        } catch (_) {}
      }
      return -1;
    }
    try {
      final idx = await _channel.invokeMethod<int>('identifyOpening', {'rs': rs, 'cs': cs});
      return idx ?? -1;
    } catch (_) {
      return -1;
    }
  }

  Future<SearchResult> search({
    required Uint8List grid,
    required int moveCount,
    required int color,
    required bool renjuRule,
    required bool centerFirst,
    required AiLevel level,
    required PlayStyle style,
    int budgetMs = 1100,
  }) async {
    if (kIsWeb) {
      if (_webApiReachable) {
        try {
          final resp = await http
              .post(
                _webApi('/api/renju/search'),
                headers: {'Content-Type': 'application/json'},
                body: jsonEncode({
                  'grid': grid.toList(),
                  'moveCount': moveCount,
                  'color': color,
                  'renjuRule': renjuRule,
                  'centerFirst': centerFirst,
                  'level': level.engineKey,
                  'styleCode': style.code,
                  'budgetMs': budgetMs,
                }),
              )
              .timeout(const Duration(seconds: 12));
          if (resp.statusCode == 200) {
            return SearchResult.fromJson(jsonDecode(resp.body) as Map<String, dynamic>);
          }
        } catch (_) {}
      }
      return _fallbackSearch(grid, moveCount, color, renjuRule, centerFirst);
    }

    try {
      final js = await _channel.invokeMethod<String>('search', {
        'grid': grid,
        'moveCount': moveCount,
        'color': color,
        'renjuRule': renjuRule,
        'centerFirst': centerFirst,
        'level': level.engineKey,
        'styleCode': style.code,
        'budgetMs': budgetMs,
      });
      if (js != null && js.isNotEmpty) {
        return SearchResult.fromJson(jsonDecode(js) as Map<String, dynamic>);
      }
    } catch (_) {}
    return _fallbackSearch(grid, moveCount, color, renjuRule, centerFirst);
  }

  // ---------------------------------------------------------------------------
  // Pure-Dart Fallback (only used if Web preview runs without preview_server.py)
  // ---------------------------------------------------------------------------
  static const _dirs = [(0, 1), (1, 0), (1, 1), (1, -1)];

  (bool, List<(int, int)>) _fallbackCheckWin(Uint8List g, int r, int c, int col, bool exactFive) {
    for (final (dr, dc) in _dirs) {
      final pts = <(int, int)>[(r, c)];
      var rr = r + dr, cc = c + dc;
      while (rr >= 0 && rr < kBoardN && cc >= 0 && cc < kBoardN && g[rr * kBoardN + cc] == col) {
        pts.add((rr, cc));
        rr += dr;
        cc += dc;
      }
      rr = r - dr;
      cc = c - dc;
      while (rr >= 0 && rr < kBoardN && cc >= 0 && cc < kBoardN && g[rr * kBoardN + cc] == col) {
        pts.insert(0, (rr, cc));
        rr -= dr;
        cc -= dc;
      }
      if (exactFive ? pts.length == 5 : pts.length >= 5) {
        return (true, pts.take(5).toList());
      }
    }
    return (false, const []);
  }

  Uint8List _fallbackForbiddenMap(Uint8List g) => Uint8List(kBoardCells);

  SearchResult _fallbackSearch(Uint8List grid, int moveCount, int color, bool renju, bool centerFirst) {
    if (moveCount == 0 && centerFirst) {
      return const SearchResult(
        bestR: 7,
        bestC: 7,
        blackWinProb: 0.54,
        wdlBlack: 0.52,
        wdlDraw: 0.04,
        wdlWhite: 0.44,
        bookHit: true,
        depthReached: 1,
        nodes: 1,
        elapsedMs: 1,
        statusCode: 7,
        backend: 'Dart Fallback',
      );
    }
    final opp = color == kBlack ? kWhite : kBlack;
    int bestR = 7, bestC = 7;
    double bestScore = -1e9;
    final scored = <(int, int, double)>[];
    for (int r = 0; r < kBoardN; r++) {
      for (int c = 0; c < kBoardN; c++) {
        if (grid[r * kBoardN + c] != kEmpty) continue;
        double s = 14.0 - math.max((r - 7).abs(), (c - 7).abs());
        for (final (dr, dc) in _dirs) {
          int own = 0, foe = 0;
          for (int k = 1; k <= 4; k++) {
            final nr = r + dr * k, nc = c + dc * k;
            if (nr < 0 || nr >= kBoardN || nc < 0 || nc >= kBoardN) break;
            if (grid[nr * kBoardN + nc] == color) {
              own++;
            } else {
              break;
            }
          }
          for (int k = 1; k <= 4; k++) {
            final nr = r - dr * k, nc = c - dc * k;
            if (nr < 0 || nr >= kBoardN || nc < 0 || nc >= kBoardN) break;
            if (grid[nr * kBoardN + nc] == color) {
              own++;
            } else {
              break;
            }
          }
          for (int k = 1; k <= 4; k++) {
            final nr = r + dr * k, nc = c + dc * k;
            if (nr < 0 || nr >= kBoardN || nc < 0 || nc >= kBoardN) break;
            if (grid[nr * kBoardN + nc] == opp) {
              foe++;
            } else {
              break;
            }
          }
          for (int k = 1; k <= 4; k++) {
            final nr = r - dr * k, nc = c - dc * k;
            if (nr < 0 || nr >= kBoardN || nc < 0 || nc >= kBoardN) break;
            if (grid[nr * kBoardN + nc] == opp) {
              foe++;
            } else {
              break;
            }
          }
          if (own >= 4) {
            s += 100000;
          } else if (foe >= 4) {
            s += 50000;
          } else if (own == 3) {
            s += 4500;
          } else if (foe == 3) {
            s += 3200;
          } else if (own == 2) {
            s += 380;
          } else if (foe == 2) {
            s += 260;
          } else if (own == 1 || foe == 1) {
            s += 28;
          }
        }
        scored.add((r, c, s));
        if (s > bestScore) {
          bestScore = s;
          bestR = r;
          bestC = c;
        }
      }
    }
    scored.sort((a, b) => b.$3.compareTo(a.$3));
    final cands = scored.take(4).map((e) => CandidateMove(
          r: e.$1,
          c: e.$2,
          winProb: 0.55,
          policyPrior: 0.25,
          threatOwn: 0.5,
        )).toList();
    return SearchResult(
      bestR: bestR,
      bestC: bestC,
      blackWinProb: 0.52,
      wdlBlack: 0.50,
      wdlDraw: 0.04,
      wdlWhite: 0.46,
      bookHit: false,
      depthReached: 2,
      nodes: scored.length,
      elapsedMs: 12,
      statusCode: 0,
      backend: 'Dart Fallback',
      candidates: cands,
    );
  }
}
