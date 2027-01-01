import QtQuick
import QtQuick.Window

// 1:1 Direct Port of TianYuan Mobile `HoshiGlassSegment` (`ios_group.dart`) + `LiquidJellyController` (`liquid_jelly.dart`)
// - Exact analytical Flutter `SpringSimulation` (mass=1.15, stiffness=205, damping=16.8; chase: m=1.05, k=340, c=21)
//   evaluated against true wall-clock elapsed time (100% identical to mobile under any refresh rate / render loop!)
// - Exact mobile `LiquidJellyController` two-mass jelly (`kTrail=195, cTrail=14.2`, `kBreath=128, cBreath=9.0`)
// - Exact mobile 13px hyperbolic rubber-band & unclipped crystal droplet geometry (`+16%` width, `+16.5px` height, `easeOutBack`)
// - Exact mobile GPU `droplet_lens.frag.qsb` immediate-layer optical refraction + 75ms VelocityTracker!
Rectangle {
    id: tabs
    property var labels: []
    property int current: 0
    signal chosen(int index)

    readonly property int count: Math.max(1, labels ? labels.length : 0)
    readonly property real pad: 3.0
    readonly property real innerW: Math.max(1.0, width - pad * 2.0)
    readonly property real innerH: Math.max(1.0, height - pad * 2.0)
    readonly property real segW: innerW / count
    readonly property real maxIdx: Math.max(0.0, count - 1.0)
    readonly property real maxRubberBandPx: 13.0
    readonly property bool useShader: !ink.opaque && GraphicsInfo.api !== GraphicsInfo.Software

    z: (lensVal > 0.01 || dragging || pointerDown) ? 40 : 0
    clip: false
    implicitHeight: 38
    implicitWidth: Math.max(100, count * 76)
    color: ink.dark ? Qt.rgba(0.11, 0.11, 0.125, 0.86) : ink.wash
    radius: height / 2
    border.width: 1
    border.color: ink.dark ? "#22ffffff" : ink.hair

    // ---- 1. Exact Analytical Flutter `SpringSimulation` State (mirrors `_posCtrl`) ----
    property real pos: Math.max(0, Math.min(maxIdx, current))
    property real posVel: 0.0
    property bool springActive: false
    property real springStart: 0.0
    property real springTarget: Math.max(0, Math.min(maxIdx, current))
    property real springInitVel: 0.0
    property real springMass: 1.15
    property real springStiffness: 205.0
    property real springDamping: 16.8
    property real springStartMs: 0.0
    property var chaseDest: null

    // ---- 2. Exact Mobile `LiquidJellyController` Two-Mass State (`liquid_jelly.dart`) ----
    property real leadPos: Math.max(0, Math.min(maxIdx, current))
    property real tailPos: Math.max(0, Math.min(maxIdx, current))
    property real tailVel: 0.0
    property real prevLeadPos: Math.max(0, Math.min(maxIdx, current))
    property real leadVel: 0.0
    property real leadAccel: 0.0
    property real breath: 0.0
    property real breathVel: 0.0
    property real edgeTension: 0.0
    property real smoothEdgeTension: 0.0
    property real _lastTickMs: 0.0

    // Pure geometric deformation outputs (ZERO skewX shearing -> crisp upright labels!)
    property real jellyScaleX: 1.0
    property real jellyScaleY: 1.0
    property real jellyLagPx: 0.0
    property real restScaleX: 1.0
    property real restScaleY: 1.0
    property real restLagPx: 0.0

    // ---- 3. Optical Droplet Bloom & Gesture State (mirrors `_lensCtrl` & `Listener`/`GestureDetector`) ----
    property real lensVal: 0.0
    property bool pointerDown: false
    property bool dragging: false
    property real pressStartX: 0.0
    property real dragGrabOffset: 0.0
    property real dragVelPx: 0.0
    property var _velSamples: []
    property bool _initialized: false
    property bool _suppressExternalGlide: false

    function clampVal(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v) }

    // Exact Flutter `Curves.easeOutBack` (s = 1.70158)
    function easeOutBack(t) {
        var s = 1.70158
        var u = t - 1.0
        return 1.0 + u * u * ((s + 1.0) * u + s)
    }

    // Exact mobile `_rubberBand` (`ios_group.dart` lines 587-598)
    function rubberBand(raw, mx, lim) {
        var coeff = 0.55
        if (raw < 0.0) {
            var overL = -raw
            return -(overL * coeff * lim) / (lim + overL * coeff)
        }
        if (raw > mx) {
            var overR = raw - mx
            return mx + (overR * coeff * lim) / (lim + overR * coeff)
        }
        return raw
    }

    // Smooth 75ms sliding-window VelocityTracker (mirrors Flutter GestureDetector VelocityTracker)
    function recordPointerSample(mx) {
        var now = Date.now()
        var arr = _velSamples
        arr.push({ t: now, x: mx })
        while (arr.length > 16 || (arr.length > 2 && now - arr[0].t > 75)) {
            arr.shift()
        }
        if (arr.length >= 2) {
            var dtMs = now - arr[0].t
            if (dtMs >= 6) {
                var rawV = ((mx - arr[0].x) * 1000.0) / dtMs
                dragVelPx = dragVelPx * 0.35 + clampVal(rawV, -2800.0, 2800.0) * 0.65
            }
        }
    }

    // Exact analytical Flutter `SpringSimulation.x(t)` & `dx(t)` (`package:flutter/physics.dart`)
    function startAnalyticalSpring(x0, target, v0, mass, stiffness, damping) {
        springStart = x0
        springTarget = target
        springInitVel = v0
        springMass = mass
        springStiffness = stiffness
        springDamping = damping
        springStartMs = Date.now()
        springActive = true
        ensureTicking()
    }

    function evalAnalyticalSpring(tSec) {
        var m = springMass, k = springStiffness, c = springDamping
        var d0 = springStart - springTarget
        var v0 = springInitVel
        var disc = c * c - 4.0 * m * k
        var x, v
        if (disc < -1e-6) {
            var r = -c / (2.0 * m)
            var w = Math.sqrt(-disc) / (2.0 * m)
            var c1 = d0
            var c2 = (v0 - r * c1) / w
            var er = Math.exp(r * tSec)
            var cosW = Math.cos(w * tSec)
            var sinW = Math.sin(w * tSec)
            x = springTarget + er * (c1 * cosW + c2 * sinW)
            v = er * ((r * c1 + w * c2) * cosW + (r * c2 - w * c1) * sinW)
        } else if (Math.abs(disc) <= 1e-6) {
            var r0 = -c / (2.0 * m)
            var c1c = d0
            var c2c = v0 - r0 * c1c
            var er0 = Math.exp(r0 * tSec)
            x = springTarget + er0 * (c1c + c2c * tSec)
            v = er0 * (c2c + r0 * (c1c + c2c * tSec))
        } else {
            var sq = Math.sqrt(disc)
            var r1 = (-c + sq) / (2.0 * m)
            var r2 = (-c - sq) / (2.0 * m)
            var c2o = (v0 - r1 * d0) / (r2 - r1)
            var c1o = d0 - c2o
            var e1 = Math.exp(r1 * tSec), e2 = Math.exp(r2 * tSec)
            x = springTarget + c1o * e1 + c2o * e2
            v = c1o * r1 * e1 + c2o * r2 * e2
        }
        return [x, v]
    }

    // Exact mobile `LiquidJellyController.computeGeometry` (`liquid_jelly.dart` lines 173-191)
    function updateJellyOutputs() {
        if (ink.reduced) {
            jellyScaleX = 1.0; jellyScaleY = 1.0; jellyLagPx = 0.0
            restScaleX = 1.0; restScaleY = 1.0; restLagPx = 0.0
            return
        }
        var lag = leadPos - tailPos
        function evalGeom(gain) {
            var lagStretch = clampVal(Math.abs(lag) * 0.22 * gain, 0.0, 0.12)
            var velStretch = clampVal(Math.min(Math.abs(tailVel), 10.0) * 0.005 * gain, 0.0, 0.045)
            var accelKick = clampVal(Math.min(Math.abs(leadAccel), 40.0) * 0.0006 * gain, 0.0, 0.025)
            var edgeStretch = clampVal(Math.abs(smoothEdgeTension) * 0.085 * gain, 0.0, 0.085)
            var breathWobble = clampVal(breath * 0.58 * gain, -0.07, 0.085)
            var stretch = clampVal(lagStretch + velStretch + accelKick + edgeStretch + breathWobble, -0.07, 0.17)
            var sx = 1.0 + stretch
            var sy = clampVal(1.0 / Math.pow(sx, 0.54), 0.90, 1.05)
            var lagPx = clampVal(-lag * 4.8 * gain, -6.0, 6.0)
            return [sx, sy, lagPx]
        }
        var gDrop = evalGeom(0.92)
        jellyScaleX = gDrop[0]; jellyScaleY = gDrop[1]; jellyLagPx = gDrop[2]
        var gRest = evalGeom(0.62)
        restScaleX = gRest[0]; restScaleY = gRest[1]; restLagPx = gRest[2]
    }

    function ensureTicking() {
        if (!physicsTick.running) {
            _lastTickMs = Date.now()
            physicsTick.start()
        }
    }

    // Exact mobile `LiquidJellyController.samplePosition` (`liquid_jelly.dart` lines 129-138)
    function samplePosition(p, explicitVel) {
        var moved = Math.abs(p - leadPos) > 0.0005
        leadPos = p
        if (explicitVel !== undefined && explicitVel !== null && Math.abs(explicitVel) > 0.05) {
            leadVel = leadVel * 0.65 + explicitVel * 0.35
        }
        if (moved || Math.abs(leadPos - tailPos) > 0.002) {
            ensureTicking()
        }
    }

    // Exact mobile `LiquidJellyController.triggerImpact` (`liquid_jelly.dart` lines 141-146)
    function triggerImpact(strength) {
        if (ink.reduced) return
        var momentum = clampVal(Math.abs(leadPos - tailPos) * 1.1 + Math.abs(tailVel) * 0.10, 0.32, 1.05)
        breathVel -= momentum * strength * 1.15
        ensureTicking()
    }

    // Exact mobile `LiquidJellyController.setEdgeTension` (`liquid_jelly.dart` lines 149-159)
    function setEdgeTension(t) {
        var clamped = clampVal(t, -1.2, 1.2)
        if (Math.abs(edgeTension) > 0.12 && clamped === 0.0) {
            breathVel -= clampVal(Math.abs(edgeTension), 0.15, 0.85) * 0.75
        }
        if (Math.abs(edgeTension - clamped) > 0.001 || Math.abs(clamped) > 0.001) {
            edgeTension = clamped
            ensureTicking()
        }
    }

    // Exact mobile `LiquidJellyController.resetTracking` (`liquid_jelly.dart` lines 162-170)
    function resetTracking(p) {
        leadPos = p
        prevLeadPos = p
        edgeTension = 0.0
        if (Math.abs(tailPos - p) > 1.5) {
            tailPos = p
            tailVel = 0.0
        }
    }

    function bloomLens() {
        settleTimer.stop()
        lensAnim.stop()
        if (ink.reduced) { lensVal = 1.0; return }
        if (lensVal < 1.0) {
            lensAnim.to = 1.0
            lensAnim.duration = 230
            lensAnim.start()
        }
    }

    function settleLens() {
        settleTimer.stop()
        lensAnim.stop()
        if (ink.reduced) { lensVal = 0.0; return }
        lensAnim.to = 0.0
        lensAnim.duration = 360
        lensAnim.start()
    }

    function scheduleSettle(ms) {
        settleTimer.interval = ms
        settleTimer.restart()
    }

    // Exact mobile `_chaseTarget` (`ios_group.dart` lines 711-718)
    function chaseTarget(dest) {
        if (chaseDest !== null && Math.abs(chaseDest - dest) < 0.02 && springActive) return
        chaseDest = dest
        startAnalyticalSpring(pos, dest, posVel, 1.05, 340.0, 21.0)
    }

    // Exact mobile `_glideTo` (`ios_group.dart` lines 694-709)
    function glideTo(dest, withDroplet, initVel) {
        if (withDroplet) {
            activeLabelsSrc.scheduleUpdate()
            bloomLens()
            scheduleSettle(340)
        } else if (!dragging && !pointerDown && (lensVal > 0.0 || lensAnim.running)) {
            if (!settleTimer.running) scheduleSettle(280)
        }
        if (ink.reduced) {
            pos = dest; leadPos = dest; tailPos = dest; prevLeadPos = dest
            posVel = 0; tailVel = 0; springActive = false; chaseDest = null
            updateJellyOutputs()
            return
        }
        var vel = (initVel !== undefined && initVel !== null) ? initVel : posVel
        chaseDest = null
        startAnalyticalSpring(pos, dest, vel, 1.15, 205.0, 16.8)
    }

    // Exact mobile `_handleDrag` (`ios_group.dart` lines 720-753)
    function handleDragX(localX) {
        if (innerW <= 0 || count <= 1) return
        var limitIdx = clampVal(maxRubberBandPx / Math.max(segW, 1.0), 0.10, 0.28)
        var raw = ((localX - pad) - segW * 0.5) / segW - dragGrabOffset
        dragGrabOffset *= 0.90

        var mapped = rubberBand(raw, maxIdx, limitIdx)
        var edgePull = raw < 0.0 ? clampVal(raw, -1.2, 0.0) : (raw > maxIdx ? clampVal(raw - maxIdx, 0.0, 1.2) : 0.0)
        setEdgeTension(edgePull)

        if (Math.abs(mapped - pos) > 0.16) {
            chaseTarget(mapped)
        } else {
            chaseDest = null
            springActive = false
            pos = mapped
            posVel = 0.0
            samplePosition(mapped, clampVal(dragVelPx / Math.max(segW, 1.0), -12.0, 12.0))
        }
    }

    Component.onCompleted: {
        var safe = clampVal(current, 0, maxIdx)
        pos = safe; springTarget = safe; leadPos = safe; tailPos = safe; prevLeadPos = safe
        _initialized = true
        activeLabelsSrc.scheduleUpdate()
    }

    onCurrentChanged: {
        if (!_initialized || _suppressExternalGlide) return
        var safe = clampVal(current, 0, maxIdx)
        if (!dragging && Math.abs(springTarget - safe) > 0.01) {
            glideTo(safe, false, posVel)
        }
    }

    onVisibleChanged: if (visible) activeLabelsSrc.scheduleUpdate()
    onLabelsChanged: activeLabelsSrc.scheduleUpdate()
    onWidthChanged: activeLabelsSrc.scheduleUpdate()
    onHeightChanged: activeLabelsSrc.scheduleUpdate()

    Connections {
        target: ink
        function onDarkChanged() { activeLabelsSrc.scheduleUpdate() }
        function onAccentChanged() { activeLabelsSrc.scheduleUpdate() }
        function onSceneThemeChanged() { activeLabelsSrc.scheduleUpdate() }
    }

    NumberAnimation {
        id: lensAnim
        target: tabs
        property: "lensVal"
        easing.type: Easing.OutCubic
        onFinished: {
            if (tabs.lensVal >= 0.99 && !tabs.dragging && !tabs.pointerDown && !settleTimer.running) {
                tabs.settleLens()
            }
        }
    }

    Timer {
        id: settleTimer
        repeat: false
        onTriggered: {
            if (!tabs.dragging && !tabs.pointerDown) tabs.settleLens()
        }
    }

    // Wall-clock VSync Ticker (100% identical to Flutter `Ticker` + `SpringSimulation` + `LiquidJellyController`)
    FrameAnimation {
        id: physicsTick
        running: false
        onTriggered: {
            var now = Date.now()
            var dt = tabs._lastTickMs > 0 ? tabs.clampVal((now - tabs._lastTickMs) / 1000.0, 0.002, 0.033) : 0.016
            tabs._lastTickMs = now

            // 1. Evaluate exact analytical Flutter SpringSimulation at true elapsed time
            if (tabs.springActive) {
                var elapsed = Math.max(0.0, (now - tabs.springStartMs) / 1000.0)
                var res = tabs.evalAnalyticalSpring(elapsed)
                tabs.pos = res[0]
                tabs.posVel = res[1]
                tabs.samplePosition(tabs.pos, tabs.posVel)
                if (Math.abs(tabs.springTarget - tabs.pos) < 0.001 && Math.abs(tabs.posVel) < 0.005) {
                    tabs.pos = tabs.springTarget
                    tabs.posVel = 0.0
                    tabs.springActive = false
                    tabs.chaseDest = null
                    tabs.leadPos = tabs.pos
                }
            }

            // 2. Exact mobile `LiquidJellyController._onTick` (`liquid_jelly.dart` lines 82-125)
            var subSteps = 2
            var h = dt / subSteps
            for (var s = 0; s < subSteps; s++) {
                var trailForce = (tabs.leadPos - tabs.tailPos) * 195.0 - tabs.tailVel * 14.2
                tabs.tailVel += trailForce * h
                tabs.tailPos += tabs.tailVel * h

                var breathForce = -tabs.breath * 128.0 - tabs.breathVel * 9.0
                tabs.breathVel += breathForce * h
                tabs.breath += tabs.breathVel * h
            }

            var instLeadVel = (tabs.leadPos - tabs.prevLeadPos) / dt
            var prevVel = tabs.leadVel
            tabs.leadVel = tabs.leadVel * 0.72 + instLeadVel * 0.28
            var instAccel = (tabs.leadVel - prevVel) / dt
            tabs.leadAccel = tabs.leadAccel * 0.78 + instAccel * 0.22
            tabs.prevLeadPos = tabs.leadPos

            var tBlend = tabs.clampVal(1.0 - Math.exp(-dt * 18.0), 0.0, 1.0)
            tabs.smoothEdgeTension += (tabs.edgeTension - tabs.smoothEdgeTension) * tBlend

            tabs.updateJellyOutputs()

            var settled = !tabs.springActive &&
                !tabs.dragging &&
                Math.abs(tabs.leadPos - tabs.tailPos) < 0.0008 &&
                Math.abs(tabs.tailVel) < 0.004 &&
                Math.abs(tabs.breath) < 0.0008 &&
                Math.abs(tabs.breathVel) < 0.004 &&
                Math.abs(tabs.leadVel) < 0.02 &&
                Math.abs(tabs.edgeTension) < 0.001 &&
                Math.abs(tabs.smoothEdgeTension) < 0.002
            if (settled) {
                tabs.tailPos = tabs.leadPos
                tabs.tailVel = 0.0
                tabs.breath = 0.0
                tabs.breathVel = 0.0
                tabs.leadVel = 0.0
                tabs.leadAccel = 0.0
                tabs.edgeTension = 0.0
                tabs.smoothEdgeTension = 0.0
                tabs.updateJellyOutputs()
                physicsTick.stop()
            }
        }
    }

    // ---- Inner Track Area ----
    Item {
        id: trackArea
        x: tabs.pad
        y: tabs.pad
        width: tabs.innerW
        height: tabs.innerH
        clip: false

        Item {
            id: activeLabelsRow
            anchors.fill: parent
            Row {
                anchors.fill: parent
                Repeater {
                    model: tabs.labels
                    delegate: Item {
                        required property string modelData
                        width: tabs.segW
                        height: trackArea.height
                        OpalText {
                            anchors { fill: parent; leftMargin: 4; rightMargin: 4 }
                            horizontalAlignment: Text.AlignHCenter
                            text: modelData
                            size: 12.5
                            font.weight: Font.DemiBold
                            color: ink.title
                        }
                    }
                }
            }
        }

        ShaderEffectSource {
            id: activeLabelsSrc
            sourceItem: activeLabelsRow
            hideSource: true
            live: false
            smooth: true
            mipmap: false
            textureSize: Qt.size(
                Math.max(4, Math.ceil(trackArea.width * Math.max(1.0, Screen.devicePixelRatio))),
                Math.max(4, Math.ceil(trackArea.height * Math.max(1.0, Screen.devicePixelRatio)))
            )
        }

        // Layer 1: Exact Mobile Resting Active Capsule Thumb (`ios_group.dart` lines 943-991)
        Item {
            id: restingThumb
            readonly property real restAlpha: tabs.clampVal(1.0 - tabs.lensVal * 1.15, 0.0, 1.0)
            readonly property real rPos: tabs.clampVal(tabs.pos, -0.18, tabs.maxIdx + 0.18)
            readonly property real rawW: tabs.segW * tabs.restScaleX
            readonly property real rawH: tabs.innerH * tabs.restScaleY
            readonly property real cx: (rPos + 0.5) * tabs.segW + tabs.restLagPx * 0.5
            readonly property real leftBound: Math.max(0.0, cx - rawW * 0.5)
            readonly property real rightBound: Math.min(tabs.innerW, cx + rawW * 0.5)
            readonly property real clampedW: Math.max(tabs.segW * 0.72, rightBound - leftBound)
            visible: tabs.current >= 0 && tabs.labels.length > 0 && restAlpha > 0.01
            opacity: restAlpha
            x: (rightBound - clampedW < 0.0) ? 0.0 : Math.min(leftBound, tabs.innerW - clampedW)
            y: (tabs.innerH - rawH) * 0.5
            width: clampedW
            height: rawH

            Rectangle {
                anchors.fill: parent
                anchors.topMargin: 1.5; anchors.bottomMargin: -1.5
                radius: height / 2
                color: ink.dark ? "#38000000" : "#14000000"
            }
            Rectangle {
                anchors.fill: parent
                radius: height / 2
                color: ink.dark ? "#3a3a3c" : "#ffffff"
                border.width: 0.8
                border.color: ink.dark ? "#28ffffff" : "#10000000"
            }
        }

        // Layer 2: Base Option Labels
        Row {
            anchors.fill: parent
            Repeater {
                model: tabs.labels
                delegate: Item {
                    required property int index
                    required property string modelData
                    readonly property bool isActive: !tabs.dragging && tabs.lensVal <= 0.08 && index === tabs.current
                    width: tabs.segW
                    height: trackArea.height
                    OpalText {
                        anchors { fill: parent; leftMargin: 4; rightMargin: 4 }
                        horizontalAlignment: Text.AlignHCenter
                        text: modelData
                        size: 12.5
                        font.weight: isActive ? Font.DemiBold : Font.Medium
                        color: isActive ? ink.title : ink.secondary
                    }
                }
            }
        }

        // Layer 3: Exact Mobile Geometry-Native Optical Liquid Glass Droplet (`ios_group.dart` lines 1006-1048)
        // Freely rubber-bands & rebounds smoothly past left/right track borders — ZERO brick-wall hard clamp!
        Item {
            id: dropletWrap
            readonly property real rawT: tabs.clampVal(tabs.lensVal, 0.0, 1.0)
            readonly property real popT: ink.reduced ? rawT : tabs.easeOutBack(rawT)
            readonly property real limitIdx: tabs.clampVal(tabs.maxRubberBandPx / Math.max(tabs.segW, 1.0), 0.10, 0.28)
            readonly property real clampedPos: tabs.clampVal(tabs.pos, -limitIdx * 1.15, tabs.maxIdx + limitIdx * 1.15)
            readonly property real baseW: tabs.segW * (1.0 + 0.16 * popT)
            readonly property real baseH: tabs.innerH + 16.5 * popT
            readonly property real dropW: baseW * tabs.jellyScaleX
            readonly property real dropH: baseH * tabs.jellyScaleY
            readonly property real centerX: (clampedPos + 0.5) * tabs.segW + tabs.jellyLagPx * 0.8
            visible: rawT > 0.01 && tabs.labels.length > 0
            z: 99
            x: centerX - dropW * 0.5
            y: (tabs.innerH - dropH) * 0.5
            width: dropW
            height: dropH

            ShaderEffect {
                anchors.fill: parent
                visible: tabs.useShader
                property vector2d dropletSize: Qt.vector2d(width, height)
                property vector2d dropletInPill: Qt.vector2d(dropletWrap.x, dropletWrap.y)
                property vector2d pillSize: Qt.vector2d(trackArea.width, trackArea.height)
                // Exact mobile crystal neutral dark/light tint (zero muddy theme wash!)
                property vector4d pillBg: Qt.vector4d(0, 0, 0, 0)
                property real darkMode: ink.dark ? 1.0 : 0.0
                property real intensity: dropletWrap.rawT
                property real pillOpacity: 0.96
                property variant activeLabels: activeLabelsSrc
                fragmentShader: "droplet_lens.frag.qsb"
            }

            Rectangle {
                anchors.fill: parent
                visible: !tabs.useShader
                radius: height / 2
                color: ink.dark ? Qt.rgba(1, 1, 1, 0.14 * dropletWrap.rawT) : Qt.rgba(1, 1, 1, 0.45 * dropletWrap.rawT)
                border.width: 1
                border.color: Qt.rgba(1, 1, 1, 0.45 * dropletWrap.rawT)
            }
        }
    }

    // ---- Unified Mouse/Touch Gesture Layer (Exact Mobile `Listener` + `GestureDetector` Behavior) ----
    MouseArea {
        id: dragArea
        anchors.fill: parent
        hoverEnabled: true
        preventStealing: true
        cursorShape: Qt.PointingHandCursor

        onPressed: function(mouse) {
            tabs.pointerDown = true
            tabs.dragging = false
            tabs.pressStartX = mouse.x
            tabs.dragVelPx = 0.0
            tabs._velSamples = [{ t: Date.now(), x: mouse.x }]
            tabs.dragGrabOffset = 0.0
            tabs.resetTracking(tabs.pos)
            tabs.triggerImpact(0.60)
            activeLabelsSrc.scheduleUpdate()
            tabs.bloomLens()
            var pressedIdx = tabs.clampVal(Math.floor((mouse.x - tabs.pad) / Math.max(tabs.segW, 1.0)), 0, tabs.count - 1)
            if (Math.abs(pressedIdx - tabs.pos) > 0.06) {
                tabs.chaseTarget(pressedIdx)
            }
        }

        onPositionChanged: function(mouse) {
            if (!tabs.pointerDown) return
            tabs.recordPointerSample(mouse.x)

            if (!tabs.dragging && Math.abs(mouse.x - tabs.pressStartX) > 4.0) {
                tabs.dragging = true
                activeLabelsSrc.scheduleUpdate()
                tabs.bloomLens()
                var rawStart = ((mouse.x - tabs.pad) - tabs.segW * 0.5) / Math.max(tabs.segW, 1.0)
                tabs.dragGrabOffset = Math.abs(rawStart - tabs.pos) < 0.55
                    ? tabs.clampVal(rawStart - tabs.pos, -0.38, 0.38)
                    : 0.0
            }
            if (tabs.dragging) {
                tabs.handleDragX(mouse.x)
            }
        }

        onReleased: function(mouse) {
            var wasDragging = tabs.dragging
            tabs.pointerDown = false
            tabs.dragGrabOffset = 0.0
            tabs.setEdgeTension(0.0)

            if (wasDragging) {
                var samples = tabs._velSamples
                if (samples.length > 0 && (Date.now() - samples[samples.length - 1].t) > 85) {
                    tabs.dragVelPx = 0.0
                }
                var finalPos = (tabs.chaseDest !== null) ? tabs.chaseDest : tabs.pos
                var flingVel = tabs.clampVal(tabs.dragVelPx / Math.max(tabs.segW, 1.0), -8.5, 8.5)
                var projected = Math.abs(flingVel) > 2.2 ? (finalPos + flingVel * 0.055) : finalPos
                var snapIdx = tabs.clampVal(Math.round(projected), 0, tabs.count - 1)
                var launchVel = (tabs.springActive && Math.abs(tabs.posVel) > Math.abs(flingVel)) ? tabs.posVel : flingVel
                tabs.chaseDest = null
                tabs.dragging = false
                tabs.triggerImpact(0.95)
                tabs._suppressExternalGlide = true
                if (snapIdx !== tabs.current) {
                    tabs.chosen(snapIdx)
                }
                tabs._suppressExternalGlide = false
                tabs.glideTo(snapIdx, false, launchVel)
                tabs.settleLens()
            } else {
                var idx = tabs.clampVal(Math.floor((mouse.x - tabs.pad) / Math.max(tabs.segW, 1.0)), 0, tabs.count - 1)
                tabs.chaseDest = null
                tabs._suppressExternalGlide = true
                if (idx !== tabs.current) {
                    tabs.chosen(idx)
                }
                tabs._suppressExternalGlide = false
                tabs.glideTo(idx, true, tabs.posVel)
            }
        }

        onCanceled: {
            tabs.pointerDown = false
            tabs.dragging = false
            tabs.chaseDest = null
            tabs.dragGrabOffset = 0.0
            tabs.setEdgeTension(0.0)
            tabs.settleLens()
            tabs.glideTo(tabs.clampVal(tabs.current, 0, tabs.maxIdx), false, 0.0)
        }
    }
}
