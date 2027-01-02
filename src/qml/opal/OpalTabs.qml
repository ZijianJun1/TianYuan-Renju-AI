import QtQuick
import QtQuick.Window

// Apple HIG Optical Liquid Glass Segmented Slider (Edge-Contained Wall-Squish + Exact Analytical Spring + Two-Mass Jelly)
// - Analytical wall-clock Flutter SpringSimulation (`m=1.15, k=205, c=21.8`, zeta=0.71 -> single arrival, ZERO multi-bounce!)
// - Lush Two-Mass Liquid Jelly (`kTrail=165, cTrail=12.2`, `kBreath=115, cBreath=7.6`) + C-infinity signed acceleration inertia
// - Liquid Edge Wall-Squish: droplet outer lip kisses `[-4.5, innerW + 4.5]` (ZERO hollow transparent ear, ZERO piercing card borders!)
//   converting arrival/edge momentum into area-preserving horizontal compression & vertical bulge + smooth organic rebound!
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
    readonly property real maxRubberBandPx: 5.0
    readonly property bool useShader: !ink.opaque && GraphicsInfo.api !== GraphicsInfo.Software

    z: (lensVal > 0.01 || dragging || pointerDown) ? 40 : 0
    clip: false
    implicitHeight: 38
    implicitWidth: Math.max(100, count * 76)
    color: ink.dark ? Qt.rgba(0.11, 0.11, 0.125, 0.86) : ink.wash
    radius: height / 2
    border.width: 1
    border.color: ink.dark ? "#22ffffff" : ink.hair

    // ---- 1. Exact Analytical Wall-Clock SpringSimulation State (zeta = 0.71 -> ZERO edge chatter!) ----
    property real pos: Math.max(0, Math.min(maxIdx, current))
    property real posVel: 0.0
    property bool springActive: false
    property real springStart: 0.0
    property real springTarget: Math.max(0, Math.min(maxIdx, current))
    property real springInitVel: 0.0
    property real springMass: 1.15
    property real springStiffness: 205.0
    property real springDamping: 21.8
    property real springStartMs: 0.0
    property bool arrivalArmed: false
    property var chaseDest: null

    // ---- 2. Lush Two-Mass Liquid Jelly & C-infinity Signed Acceleration Inertia ----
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

    // Area-preserving geometric deformation (ZERO skewX shearing -> razor-crisp upright text!)
    property real jellyScaleX: 1.0
    property real jellyScaleY: 1.0
    property real jellyLagPx: 0.0
    property real restScaleX: 1.0
    property real restScaleY: 1.0
    property real restLagPx: 0.0

    // ---- 3. Optical Droplet Bloom & Gesture State ----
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
    function smoothTanh(x) { if (x > 6.0) return 1.0; if (x < -6.0) return -1.0; var e = Math.exp(2.0 * x); return (e - 1.0) / (e + 1.0) }

    function easeOutBack(t) {
        var s = 1.65
        var u = t - 1.0
        return 1.0 + u * u * ((s + 1.0) * u + s)
    }

    function rubberBand(raw, mx, lim) {
        var coeff = 0.50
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

    function updateJellyOutputs() {
        if (ink.reduced) {
            jellyScaleX = 1.0; jellyScaleY = 1.0; jellyLagPx = 0.0
            restScaleX = 1.0; restScaleY = 1.0; restLagPx = 0.0
            return
        }
        var lag = leadPos - tailPos
        // C-infinity smooth Tension (+) during acceleration vs Compression (-) when tail catches up on arrival!
        var tensionBlend = 0.25 + 0.75 * smoothTanh((lag * tailVel) * 4.5)
        var signedLag = Math.abs(lag) * tensionBlend
        // C-infinity smooth Signed Acceleration Inertia (+stretch speeding up, -squash braking/reversing!)
        var signedAccel = leadAccel * smoothTanh(leadVel * 1.4)

        function evalGeom(gain) {
            var lagStretch = clampVal(signedLag * 0.28 * gain, -0.075, 0.135)
            var velStretch = clampVal(Math.min(Math.abs(tailVel), 10.0) * 0.0075 * gain, 0.0, 0.058)
            var accelKick = clampVal(clampVal(signedAccel, -50.0, 50.0) * 0.0013 * gain, -0.048, 0.048)
            // Pulling against outer edge squishes horizontally (-0.065) & bulges vertically like real water against glass!
            var edgeSquish = clampVal(-Math.abs(smoothEdgeTension) * 0.065 * gain, -0.065, 0.0)
            var breathWobble = clampVal(breath * 0.68 * gain, -0.095, 0.10)
            var stretch = clampVal(lagStretch + velStretch + accelKick + edgeSquish + breathWobble, -0.10, 0.20)
            var sx = 1.0 + stretch
            var sy = clampVal(1.0 / Math.pow(sx, 0.56), 0.89, 1.07)
            var lagPx = clampVal(-lag * 5.2 * gain, -6.5, 6.5)
            return [sx, sy, lagPx]
        }
        var gDrop = evalGeom(0.95)
        jellyScaleX = gDrop[0]; jellyScaleY = gDrop[1]; jellyLagPx = gDrop[2]
        var gRest = evalGeom(0.75)
        restScaleX = gRest[0]; restScaleY = gRest[1]; restLagPx = gRest[2]
    }

    function ensureTicking() {
        if (!physicsTick.running) {
            _lastTickMs = Date.now()
            physicsTick.start()
        }
    }

    function samplePosition(p, explicitVel) {
        var moved = Math.abs(p - leadPos) > 0.0005
        leadPos = p
        if (explicitVel !== undefined && explicitVel !== null && Math.abs(explicitVel) > 0.05) {
            leadVel = leadVel * 0.60 + explicitVel * 0.40
        }
        if (moved || Math.abs(leadPos - tailPos) > 0.002) {
            ensureTicking()
        }
    }

    function triggerImpact(strength) {
        if (ink.reduced) return
        var momentum = clampVal(Math.abs(leadPos - tailPos) * 1.1 + Math.abs(tailVel) * 0.12 + Math.abs(posVel) * 0.08, 0.40, 1.15)
        breathVel -= momentum * strength * 1.25
        ensureTicking()
    }

    function setEdgeTension(t) {
        var clamped = clampVal(t, -1.2, 1.2)
        if (Math.abs(edgeTension) > 0.10 && clamped === 0.0) {
            breathVel -= clampVal(Math.abs(edgeTension), 0.18, 0.90) * 0.95
        }
        if (Math.abs(edgeTension - clamped) > 0.001 || Math.abs(clamped) > 0.001) {
            edgeTension = clamped
            ensureTicking()
        }
    }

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
            lensAnim.duration = 210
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

    function chaseTarget(dest) {
        if (chaseDest !== null && Math.abs(chaseDest - dest) < 0.02 && springActive) return
        chaseDest = dest
        startAnalyticalSpring(pos, dest, clampVal(posVel, -7.5, 7.5), 1.05, 290.0, 24.5)
    }

    function glideTo(dest, withDroplet, initVel) {
        if (withDroplet) {
            activeLabelsSrc.scheduleUpdate()
            bloomLens()
            scheduleSettle(290)
        } else if (!dragging && !pointerDown && (lensVal > 0.0 || lensAnim.running)) {
            if (!settleTimer.running) scheduleSettle(100)
        }
        if (ink.reduced) {
            pos = dest; leadPos = dest; tailPos = dest; prevLeadPos = dest
            posVel = 0; tailVel = 0; springActive = false; chaseDest = null; arrivalArmed = false
            updateJellyOutputs()
            return
        }
        // Cap handed-over velocity cleanly so clicks NEVER catapult past the outer border!
        var vel = clampVal((initVel !== undefined && initVel !== null) ? initVel : posVel, -7.5, 7.5)
        if (dest <= 0.0 && pos <= 0.06 && vel < 0.0) {
            breathVel -= clampVal(Math.abs(vel) * 0.16, 0.25, 0.95)
            vel = 0.0
        } else if (dest >= maxIdx && pos >= maxIdx - 0.06 && vel > 0.0) {
            breathVel -= clampVal(Math.abs(vel) * 0.16, 0.25, 0.95)
            vel = 0.0
        }
        chaseDest = null
        arrivalArmed = Math.abs(dest - pos) > 0.22
        startAnalyticalSpring(pos, dest, vel, 1.15, 205.0, 21.8)
    }

    function handleDragX(localX) {
        if (innerW <= 0 || count <= 1) return
        var limitIdx = clampVal(maxRubberBandPx / Math.max(segW, 1.0), 0.035, 0.08)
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
            arrivalArmed = false
            pos = mapped
            posVel = 0.0
            samplePosition(mapped, clampVal(dragVelPx / Math.max(segW, 1.0), -12.0, 12.0))
        }
    }

    function cancelInteraction() {
        pointerDown = false
        dragging = false
        chaseDest = null
        arrivalArmed = false
        dragGrabOffset = 0.0
        setEdgeTension(0.0)
        settleLens()
        glideTo(clampVal(current, 0, maxIdx), false, 0.0)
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

    // Safety invariant: if OS focus leaves the window (Alt+Tab / screenshot overlay), NEVER leave droplet stuck open!
    Connections {
        target: tabs.Window.window
        function onActiveChanged() {
            if (tabs.Window.window && !tabs.Window.window.active && (tabs.pointerDown || tabs.dragging)) {
                tabs.cancelInteraction()
            }
        }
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

    FrameAnimation {
        id: physicsTick
        running: false
        onTriggered: {
            var now = Date.now()
            var dt = tabs._lastTickMs > 0 ? tabs.clampVal((now - tabs._lastTickMs) / 1000.0, 0.002, 0.033) : 0.016
            tabs._lastTickMs = now

            if (tabs.springActive) {
                var elapsed = Math.max(0.0, (now - tabs.springStartMs) / 1000.0)
                var res = tabs.evalAnalyticalSpring(elapsed)
                tabs.pos = res[0]
                tabs.posVel = res[1]
                tabs.samplePosition(tabs.pos, tabs.posVel)

                // Crisp liquid arrival squish the exact moment the gliding droplet lands on the target tab!
                if (tabs.arrivalArmed && Math.abs(tabs.springTarget - tabs.pos) < 0.09) {
                    tabs.arrivalArmed = false
                    var arrMom = tabs.clampVal(Math.abs(tabs.posVel) * 0.14 + Math.abs(tabs.tailVel) * 0.12, 0.42, 1.15)
                    tabs.breathVel -= arrMom * 1.25
                }

                if (Math.abs(tabs.springTarget - tabs.pos) < 0.0012 && Math.abs(tabs.posVel) < 0.006) {
                    tabs.pos = tabs.springTarget
                    tabs.posVel = 0.0
                    tabs.springActive = false
                    tabs.chaseDest = null
                    tabs.arrivalArmed = false
                    tabs.leadPos = tabs.pos
                }
            }

            // Lush under-damped two-mass jelly (4x sub-stepping)
            var subSteps = 4
            var h = dt / subSteps
            for (var s = 0; s < subSteps; s++) {
                var trailForce = (tabs.leadPos - tabs.tailPos) * 165.0 - tabs.tailVel * 12.2
                tabs.tailVel += trailForce * h
                tabs.tailPos += tabs.tailVel * h

                var breathForce = -tabs.breath * 115.0 - tabs.breathVel * 7.6
                tabs.breathVel += breathForce * h
                tabs.breath += tabs.breathVel * h
            }

            var instLeadVel = (tabs.leadPos - tabs.prevLeadPos) / dt
            var prevVel = tabs.leadVel
            tabs.leadVel = tabs.leadVel * 0.62 + instLeadVel * 0.38
            var instAccel = (tabs.leadVel - prevVel) / dt
            tabs.leadAccel = tabs.leadAccel * 0.68 + tabs.clampVal(instAccel, -50.0, 50.0) * 0.32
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
                Math.abs(tabs.leadAccel) < 0.15 &&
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

        // Layer 1: Resting Active Capsule Thumb (wall-squishes cleanly inside track during landing settle!)
        Item {
            id: restingThumb
            readonly property real restAlpha: tabs.clampVal(1.0 - tabs.lensVal * 1.15, 0.0, 1.0)
            readonly property real rPos: tabs.clampVal(tabs.pos, -0.09, tabs.maxIdx + 0.09)
            readonly property real rawW: tabs.segW * tabs.restScaleX
            readonly property real rawH: tabs.innerH * tabs.restScaleY
            readonly property real cx: (rPos + 0.5) * tabs.segW + tabs.restLagPx * 0.5
            readonly property real leftBound: Math.max(0.0, cx - rawW * 0.5)
            readonly property real rightBound: Math.min(tabs.innerW, cx + rawW * 0.5)
            readonly property real clampedW: Math.max(tabs.segW * 0.78, rightBound - leftBound)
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

        // Layer 3: Edge-Contained Optical Liquid Glass Droplet with True Wall-Squish Compression!
        // - Full horizontal acceleration stretch & crystal optical refraction while gliding across the track;
        // - Outer lip kisses `[-4.5, innerW + 4.5]` cleanly (NEVER pierces card borders, ZERO hollow transparent glass ear!),
        //   compressing inward & bulging vertically like a real water droplet squishing against the edge!
        Item {
            id: dropletWrap
            readonly property real rawT: tabs.clampVal(tabs.lensVal, 0.0, 1.0)
            readonly property real popT: ink.reduced ? rawT : tabs.easeOutBack(rawT)
            readonly property real limitIdx: tabs.clampVal(tabs.maxRubberBandPx / Math.max(tabs.segW, 1.0), 0.035, 0.08)
            readonly property real clampedPos: tabs.clampVal(tabs.pos, -limitIdx, tabs.maxIdx + limitIdx)
            readonly property real baseW: tabs.segW + Math.min(11.0, tabs.segW * 0.10) * popT
            readonly property real baseH: tabs.innerH + 15.0 * popT
            readonly property real rawDropW: baseW * tabs.jellyScaleX
            readonly property real rawDropH: baseH * tabs.jellyScaleY
            readonly property real centerX: (clampedPos + 0.5) * tabs.segW + tabs.jellyLagPx * 0.85

            // Smooth Liquid Wall-Squish Envelope (max +/-4.5px outside inner track = 1.5px past outer pill, 10px inside card!)
            readonly property real envMin: -4.5
            readonly property real envMax: tabs.innerW + 4.5
            readonly property real desiredL: centerX - rawDropW * 0.5
            readonly property real desiredR: centerX + rawDropW * 0.5
            readonly property real clampedL: Math.max(envMin, desiredL)
            readonly property real clampedR: Math.min(envMax, desiredR)
            readonly property real finalW: Math.max(tabs.segW * 0.84, Math.min(envMax - envMin, clampedR - clampedL))
            readonly property real finalX: (clampedR - finalW < envMin) ? envMin : Math.min(clampedL, envMax - finalW)
            readonly property real squishRatio: finalW / Math.max(1.0, rawDropW)
            readonly property real finalH: rawDropH * tabs.clampVal(1.0 / Math.pow(squishRatio, 0.45), 0.96, 1.10)

            visible: rawT > 0.01 && tabs.labels.length > 0
            z: 99
            x: finalX
            y: (tabs.innerH - finalH) * 0.5
            width: finalW
            height: finalH

            ShaderEffect {
                anchors.fill: parent
                visible: tabs.useShader
                property vector2d dropletSize: Qt.vector2d(width, height)
                property vector2d dropletInPill: Qt.vector2d(dropletWrap.x, dropletWrap.y)
                property vector2d pillSize: Qt.vector2d(trackArea.width, trackArea.height)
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

    // ---- Unified Mouse/Touch Gesture Layer ----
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
            tabs.triggerImpact(0.65)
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
                var flingVel = tabs.clampVal(tabs.dragVelPx / Math.max(tabs.segW, 1.0), -7.5, 7.5)
                var projected = Math.abs(flingVel) > 2.2 ? (finalPos + flingVel * 0.055) : finalPos
                var snapIdx = tabs.clampVal(Math.round(projected), 0, tabs.count - 1)
                var launchVel = (tabs.springActive && Math.abs(tabs.posVel) > Math.abs(flingVel)) ? tabs.posVel : flingVel
                tabs.chaseDest = null
                tabs.dragging = false
                if (Math.abs(snapIdx - tabs.pos) <= 0.22) {
                    tabs.triggerImpact(0.95)
                }
                tabs._suppressExternalGlide = true
                if (snapIdx !== tabs.current) {
                    tabs.chosen(snapIdx)
                }
                tabs._suppressExternalGlide = false
                tabs.glideTo(snapIdx, false, launchVel)
                tabs.scheduleSettle(95)
            } else {
                var idx = tabs.clampVal(Math.floor((mouse.x - tabs.pad) / Math.max(tabs.segW, 1.0)), 0, tabs.count - 1)
                tabs.chaseDest = null
                if (Math.abs(idx - tabs.pos) <= 0.22) {
                    tabs.triggerImpact(0.85)
                }
                tabs._suppressExternalGlide = true
                if (idx !== tabs.current) {
                    tabs.chosen(idx)
                }
                tabs._suppressExternalGlide = false
                tabs.glideTo(idx, true, tabs.posVel)
            }
        }

        onCanceled: tabs.cancelInteraction()
    }
}
