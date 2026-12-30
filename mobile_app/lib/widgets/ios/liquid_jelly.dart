import 'dart:math' as math;
import 'package:cupertino_ui/cupertino_ui.dart';
import 'package:flutter/scheduler.dart';

/// Pure geometric capsule deformation parameters computed by [LiquidJellyController].
///
/// Crucially, these modify the droplet's **actual geometric width, height, and screen offset**
/// BEFORE the optical shader runs — rather than post-warping the rendered texture with a
/// `Transform(scale/skew)`. As a result:
/// - The Liquid Glass capsule physically stretches, squashes (area-preserving), and bounces
///   like a smooth organic water drop during both finger dragging and spring flight;
/// - Icons, Chinese labels, and underlying chessboard/stones NEVER stretch into ovals or slant!
class JellyGeometry {
  final double scaleX;
  final double scaleY;
  final double lagShiftPx;

  const JellyGeometry({
    required this.scaleX,
    required this.scaleY,
    required this.lagShiftPx,
  });

  static const identity = JellyGeometry(scaleX: 1.0, scaleY: 1.0, lagShiftPx: 0.0);
}

/// Refined Apple HIG Two-Mass Physical Liquid Jelly & Acceleration Inertia Engine:
/// - Mass 1 (`_tailPos`): spring-coupled elastic trailing mass chasing finger/slider position,
///   creating restrained, physically natural horizontal elongation during fast swipes/acceleration.
/// - Mass 2 (`_breath`): lush, velvety under-damped radial squash/rebound oscillator (~480ms settle).
/// - Strictly restrained per Apple HIG `motion.md` & `liquid-glass.md`:
///   * Zero `skewX` shearing (icons & text always stay razor-crisp and upright!)
///   * Restrained area-preserving capsule stretch (`scaleX` 0.93..1.16, `scaleY` 0.92..1.05)
///   * Honors `Reduce Motion` (`disableAnimations`) automatically.
class LiquidJellyController extends ChangeNotifier {
  late final Ticker _ticker;
  Duration _lastElapsed = Duration.zero;

  // Mass 1: Elastic trailing mass chasing lead position (drives authentic drag elongation)
  double _leadPos;
  double _tailPos;
  double _tailVel = 0.0;
  double _prevLeadPos;
  double _leadVel = 0.0;
  double _leadAccel = 0.0;

  // Mass 2: Velvety under-damped jelly breath/squash oscillator (drives ~480ms organic landing settle)
  double _breath = 0.0;
  double _breathVel = 0.0;

  // Rubber-band edge pull tension (signed: <0 left edge pull, >0 right edge pull)
  double _edgeTension = 0.0;
  double _smoothEdgeTension = 0.0;

  // Calibrated for smooth, refined Apple fluid motion (~480ms velvety recovery, zero cartoonish overshoot)
  static const double _kTrail = 195.0;
  static const double _cTrail = 14.2;
  static const double _kBreath = 128.0;
  static const double _cBreath = 9.0;

  LiquidJellyController({required TickerProvider vsync, double initialPos = 0.0})
      : _leadPos = initialPos,
        _tailPos = initialPos,
        _prevLeadPos = initialPos {
    _ticker = vsync.createTicker(_onTick);
  }

  void _ensureTicking() {
    if (!_ticker.isActive) {
      _lastElapsed = Duration.zero;
      _ticker.start();
    }
  }

  void _onTick(Duration elapsed) {
    double dt = 0.016;
    if (_lastElapsed != Duration.zero) {
      dt = ((elapsed - _lastElapsed).inMicroseconds / 1e6).clamp(0.002, 0.033);
    }
    _lastElapsed = elapsed;

    // 2x sub-stepping for smooth spring integration even on 60Hz frames
    const int subSteps = 2;
    final h = dt / subSteps;
    for (int s = 0; s < subSteps; s++) {
      final trailForce = (_leadPos - _tailPos) * _kTrail - _tailVel * _cTrail;
      _tailVel += trailForce * h;
      _tailPos += _tailVel * h;

      final breathForce = -_breath * _kBreath - _breathVel * _cBreath;
      _breathVel += breathForce * h;
      _breath += _breathVel * h;
    }

    final instLeadVel = (_leadPos - _prevLeadPos) / dt;
    final prevVel = _leadVel;
    _leadVel = _leadVel * 0.72 + instLeadVel * 0.28;
    final instAccel = (_leadVel - prevVel) / dt;
    _leadAccel = _leadAccel * 0.78 + instAccel * 0.22;
    _prevLeadPos = _leadPos;

    // Smoothly track rubber-band edge pull tension (zero frame-snap when releasing edge pull!)
    final tensionBlend = (1.0 - math.exp(-dt * 18.0)).clamp(0.0, 1.0);
    _smoothEdgeTension += (_edgeTension - _smoothEdgeTension) * tensionBlend;

    notifyListeners();

    final settled = (_leadPos - _tailPos).abs() < 0.0008 &&
        _tailVel.abs() < 0.004 &&
        _breath.abs() < 0.0008 &&
        _breathVel.abs() < 0.004 &&
        _leadVel.abs() < 0.02 &&
        _edgeTension.abs() < 0.001 &&
        _smoothEdgeTension.abs() < 0.002;
    if (settled) {
      _tailPos = _leadPos;
      _tailVel = 0.0;
      _breath = 0.0;
      _breathVel = 0.0;
      _leadVel = 0.0;
      _leadAccel = 0.0;
      _edgeTension = 0.0;
      _smoothEdgeTension = 0.0;
      _ticker.stop();
    }
  }

  /// Feed every position update (both continuous finger dragging AND spring controller ticks).
  void samplePosition(double pos, {double? explicitVelocity}) {
    final moved = (pos - _leadPos).abs() > 0.0005;
    _leadPos = pos;
    if (explicitVelocity != null && explicitVelocity.abs() > 0.05) {
      _leadVel = _leadVel * 0.65 + explicitVelocity * 0.35;
    }
    if (moved || (_leadPos - _tailPos).abs() > 0.002) {
      _ensureTicking();
    }
  }

  /// Velvety elastic jelly impulse on touch down / snap landing.
  void triggerImpact({double strength = 1.0}) {
    final momentum = ((_leadPos - _tailPos).abs() * 1.1 + _tailVel.abs() * 0.10).clamp(0.32, 1.05);
    final kick = momentum * strength;
    _breathVel -= kick * 1.15;
    _ensureTicking();
  }

  /// Feed signed rubber-band overscroll pull when dragging past left (<0) or right (>0) border.
  void setEdgeTension(double tension) {
    final clamped = tension.clamp(-1.2, 1.2);
    // Releasing a noticeable edge pull triggers a subtle, natural snap-back jelly rebound!
    if (_edgeTension.abs() > 0.12 && clamped == 0.0) {
      _breathVel -= _edgeTension.abs().clamp(0.15, 0.85) * 0.75;
    }
    if ((_edgeTension - clamped).abs() > 0.001 || clamped.abs() > 0.001) {
      _edgeTension = clamped;
      _ensureTicking();
    }
  }

  /// Sync cleanly when a fresh touch begins.
  void resetTracking(double pos) {
    _leadPos = pos;
    _prevLeadPos = pos;
    _edgeTension = 0.0;
    if ((_tailPos - pos).abs() > 1.5) {
      _tailPos = pos;
      _tailVel = 0.0;
    }
  }

  /// Computes restrained, area-preserving geometric capsule dimensions (ZERO skew/shear!).
  JellyGeometry computeGeometry({double gain = 1.0, bool reduceMotion = false}) {
    if (reduceMotion) return JellyGeometry.identity;

    final lag = _leadPos - _tailPos;
    final lagStretch = (lag.abs() * 0.22 * gain).clamp(0.0, 0.12);
    final velStretch = (math.min(_tailVel.abs(), 10.0) * 0.005 * gain).clamp(0.0, 0.045);
    final accelKick = (math.min(_leadAccel.abs(), 40.0) * 0.0006 * gain).clamp(0.0, 0.025);
    final edgeStretch = (_smoothEdgeTension.abs() * 0.085 * gain).clamp(0.0, 0.085);
    final breathWobble = (_breath * 0.58 * gain).clamp(-0.07, 0.085);

    final stretch = (lagStretch + velStretch + accelKick + edgeStretch + breathWobble).clamp(-0.07, 0.17);
    final sx = 1.0 + stretch;
    // Area-preserving vertical counter-squash (subtle & refined, never crushed flat!)
    final sy = (1.0 / math.pow(sx, 0.54)).clamp(0.90, 1.05);
    // Gentle liquid center-of-mass lag (applied cleanly to Positioned & shader scene UVs!)
    final lagShiftPx = (-lag * 4.8 * gain).clamp(-6.0, 6.0);

    return JellyGeometry(scaleX: sx, scaleY: sy, lagShiftPx: lagShiftPx);
  }

  @override
  void dispose() {
    _ticker.dispose();
    super.dispose();
  }
}
