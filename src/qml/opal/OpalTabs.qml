import QtQuick
import QtQuick.Window

// Apple HIG 1:1 Optical Liquid Glass Segmented Slider (True Liquid Jelly + Acceleration Inertia + Zero Edge Chatter)
// Decoupled Dual-Physics Architecture:
//   1. Position Spring (`pos`): fluid single-arrival spring (zeta = 0.74) + soft liquid edge cushion ->
//      preserves full flick momentum across the track while smoothly absorbing edge impact into jelly squash
//      (ZERO rapid wall pinball bouncing!).
//   2. Two-Mass Liquid Jelly & Signed Acceleration Inertia (`tailPos` zeta = 0.45 + `breath` zeta = 0.34):
//      - Accelerating / gliding: trailing mass lags & stretches droplet horizontally (up to 1.22x) while thinning vertically;
//      - Braking / reversing / landing: inertia & trailing mass compress droplet horizontally (down to 0.89x) and bulge vertically (1.07x),
//        followed by a velvety ~500ms organic jelly rebound!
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
    readonly property real maxRubberBandPx: 5.5
    readonly property bool useShader: !ink.opaque && GraphicsInfo.api !== GraphicsInfo.Software

    z: (lensVal > 0.01 || dragging || pointerDown) ? 40 : 0
    clip: false
    implicitHeight: 36
    implicitWidth: Math.max(100, count * 76)
    color: ink.wash
    radius: height / 2
    border.width: 1
    border.color: ink.hair

    // ---- 1. Smooth Position State (zeta = 0.74 + Soft Liquid Edge Cushion) ----
    property real pos: Math.max(0, Math.min(maxIdx, current))
    property real posVel: 0.0
    property real targetPos: Math.max(0, Math.min(maxIdx, current))
    property bool springActive: false
    property bool chaseMode: false
    property bool arrivalArmed: false

    // ---- 2. Lush Two-Mass Liquid Jelly & Signed Acceleration Inertia ----
    property real tailPos: Math.max(0, Math.min(maxIdx, current))
    property real tailVel: 0.0
    property real prevLeadPos: Math.max(0, Math.min(maxIdx, current))
    property real leadVel: 0.0
    property real leadAccel: 0.0
    property real breath: 0.0
    property real breathVel: 0.0
    property real edgeTension: 0.0
    property real smoothEdgeTension: 0.0

    // Area-preserving geometric deformation (ZERO skewX shearing -> crisp upright text!)
    property real jellyScaleX: 1.0
    property real jellyScaleY: 1.0
    property real jellyLagPx: 0.0
    property real restScaleX: 1.0
    property real restScaleY: 1.0
    property real restLagPx: 0.0

    // Optical droplet bloom 0..1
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

    // 70ms sliding-window velocity tracker (mirrors Flutter VelocityTracker -> smooth flicks on 125-1000Hz mice!)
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

    function updateJellyOutputs() {
        if (ink.reduced) {
            jellyScaleX = 1.0; jellyScaleY = 1.0; jellyLagPx = 0.0
            restScaleX = 1.0; restScaleY = 1.0; restLagPx = 0.0
            return
        }
        var lag = pos - tailPos
        // C-infinity smooth Fluid Tension (+) vs Compression (-) — ZERO single-frame sign jumps!
        var tensionBlend = 0.22 + 0.78 * smoothTanh((lag * tailVel) * 4.5)
        var signedLag = Math.abs(lag) * tensionBlend

        // C-infinity smooth Signed Acceleration Inertia:
        // - Speeding up in travel direction -> +elongation; Braking / reversing -> -squash; Idle -> 0!
        var signedAccel = leadAccel * smoothTanh(leadVel * 1.4)

        function evalGeom(gain) {
            var lagStretch = clampVal(signedLag * 0.32 * gain, -0.085, 0.145)
            var velStretch = clampVal(Math.min(Math.abs(tailVel), 10.0) * 0.0085 * gain, 0.0, 0.065)
            var accelKick = clampVal(clampVal(signedAccel, -55.0, 55.0) * 0.00145 * gain, -0.055, 0.055)
            var edgeStretch = clampVal(Math.abs(smoothEdgeTension) * 0.095 * gain, 0.0, 0.095)
            var breathWobble = clampVal(breath * 0.72 * gain, -0.105, 0.11)
            var stretch = clampVal(lagStretch + velStretch + accelKick + edgeStretch + breathWobble, -0.11, 0.22)
            var sx = 1.0 + stretch
            // Area-preserving vertical counter-deformation (stretches thin when fast, bulges tall when squished!)
            var sy = clampVal(1.0 / Math.pow(sx, 0.58), 0.87, 1.08)
            var lagPx = clampVal(-lag * 6.0 * gain, -7.5, 7.5)
            return [sx, sy, lagPx]
        }
        var gDrop = evalGeom(1.0)
        jellyScaleX = gDrop[0]; jellyScaleY = gDrop[1]; jellyLagPx = gDrop[2]
        var gRest = evalGeom(0.78)
        restScaleX = gRest[0]; restScaleY = gRest[1]; restLagPx = gRest[2]
    }

    function ensurePhysicsRunning() {
        if (!physicsTick.running) physicsTick.start()
    }

    function resetTracking(p) {
        prevLeadPos = p
        edgeTension = 0.0
        if (Math.abs(tailPos - p) > 1.5) {
            tailPos = p
            tailVel = 0.0
        }
    }

    function triggerImpact(strength) {
        if (ink.reduced) return
        var momentum = clampVal(Math.abs(pos - tailPos) * 1.15 + Math.abs(tailVel) * 0.13 + Math.abs(posVel) * 0.09, 0.45, 1.25)
        breathVel -= momentum * strength * 1.35
        ensurePhysicsRunning()
    }

    function setEdgeTension(t) {
        var clamped = clampVal(t, -1.2, 1.2)
        if (Math.abs(edgeTension) > 0.10 && clamped === 0.0) {
            breathVel -= clampVal(Math.abs(edgeTension), 0.22, 0.95) * 1.05
        }
        if (Math.abs(edgeTension - clamped) > 0.001 || Math.abs(clamped) > 0.001) {
            edgeTension = clamped
            ensurePhysicsRunning()
        }
    }

    function bloomLens() {
        settleTimer.stop()
        lensAnim.stop()
        if (ink.reduced) {
            lensVal = 1.0
            return
        }
        lensAnim.to = 1.0
        lensAnim.duration = 210
        lensAnim.start()
    }

    function settleLens() {
        settleTimer.stop()
        lensAnim.stop()
        if (ink.reduced) {
            lensVal = 0.0
            return
        }
        lensAnim.to = 0.0
        lensAnim.duration = 420
        lensAnim.start()
    }

    function scheduleSettle(ms) {
        settleTimer.interval = ms
        settleTimer.restart()
    }

    function chaseTarget(dest) {
        if (chaseMode && springActive && Math.abs(targetPos - dest) < 0.02) return
        targetPos = dest
        chaseMode = true
        springActive = true
        ensurePhysicsRunning()
    }

    function glideTo(dest, withDroplet, initVel) {
        if (withDroplet) {
            activeLabelsSrc.scheduleUpdate()
            bloomLens()
            scheduleSettle(360)
        } else if (!dragging && !pointerDown && (lensVal > 0.0 || lensAnim.running)) {
            if (!settleTimer.running) scheduleSettle(120)
        }
        if (ink.reduced) {
            pos = dest; tailPos = dest; prevLeadPos = dest; posVel = 0; tailVel = 0
            springActive = false; chaseMode = false; arrivalArmed = false
            updateJellyOutputs()
            return
        }
        var v = (initVel !== undefined && initVel !== null) ? initVel : posVel
        // ONLY guard velocity when ALREADY sitting at/past the outer boundary (NEVER kill mid-flight momentum!)
        if (dest <= 0.0 && pos <= 0.08 && v < 0.0) {
            breathVel -= clampVal(Math.abs(v) * 0.18, 0.28, 1.15)
            v = 0.0
        } else if (dest >= maxIdx && pos >= maxIdx - 0.08 && v > 0.0) {
            breathVel -= clampVal(Math.abs(v) * 0.18, 0.28, 1.15)
            v = 0.0
        }
        posVel = clampVal(v, -7.8, 7.8)
        targetPos = dest
        chaseMode = false
        arrivalArmed = Math.abs(dest - pos) > 0.22
        springActive = true
        ensurePhysicsRunning()
    }

    function handleDragX(localX) {
        if (innerW <= 0 || count <= 1) return
        var limitIdx = clampVal(maxRubberBandPx / Math.max(segW, 1.0), 0.035, 0.09)
        var raw = ((localX - pad) - segW * 0.5) / segW - dragGrabOffset
        dragGrabOffset *= 0.88

        var mapped = rubberBand(raw, maxIdx, limitIdx)
        var edgePull = raw < 0.0 ? clampVal(raw, -1.2, 0.0) : (raw > maxIdx ? clampVal(raw - maxIdx, 0.0, 1.2) : 0.0)
        setEdgeTension(edgePull)

        if (Math.abs(mapped - pos) > 0.18) {
            chaseTarget(mapped)
        } else {
            chaseMode = false
            springActive = false
            arrivalArmed = false
            pos = mapped
            posVel = 0.0
            var ev = clampVal(dragVelPx / Math.max(segW, 1.0), -14.0, 14.0)
            var oldV = leadVel
            leadVel = leadVel * 0.52 + ev * 0.48
            var instA = clampVal((leadVel - oldV) * 55.0, -55.0, 55.0)
            leadAccel = leadAccel * 0.60 + instA * 0.40
            ensurePhysicsRunning()
        }
    }

    Component.onCompleted: {
        var safe = clampVal(current, 0, maxIdx)
        pos = safe; targetPos = safe; tailPos = safe; prevLeadPos = safe
        _initialized = true
        activeLabelsSrc.scheduleUpdate()
    }

    onCurrentChanged: {
        if (!_initialized || _suppressExternalGlide) return
        var safe = clampVal(current, 0, maxIdx)
        if (!dragging && Math.abs(targetPos - safe) > 0.01) {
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

    // Native VSync Dual-System Integrator (4x sub-stepping -> zero Euler drift):
    // - Smooth fluid single-arrival position spring (zeta = 0.74 + soft liquid edge cushion -> ZERO edge pinball!)
    // - Lush two-mass jelly shape (tailPos zeta = 0.45, breath zeta = 0.34 -> unmistakable stretch, squash & ~500ms rebound!)
    FrameAnimation {
        id: physicsTick
        running: false
        onTriggered: {
            var dt = tabs.clampVal(frameTime, 0.002, 0.033)
            var subSteps = 4
            var h = dt / subSteps
            var edgeLim = tabs.clampVal(tabs.maxRubberBandPx / Math.max(tabs.segW, 1.0), 0.04, 0.09)

            for (var s = 0; s < subSteps; s++) {
                if (tabs.springActive) {
                    var kP = tabs.chaseMode ? 230.0 : 185.0
                    var cP = tabs.chaseMode ? 22.8 : 20.2
                    var fP = (tabs.targetPos - tabs.pos) * kP - tabs.posVel * cP

                    // Soft liquid edge cushion: absorbs outward edge momentum into jelly squash (zero wall chatter!)
                    if (tabs.pos < 0.0 && tabs.posVel < 0.0) {
                        var extraC = 28.0 + Math.min(1.0, (-tabs.pos) / edgeLim) * 44.0
                        fP -= tabs.posVel * extraC
                        tabs.breathVel -= Math.min(Math.abs(tabs.posVel), 6.5) * 0.55 * h
                    } else if (tabs.pos > tabs.maxIdx && tabs.posVel > 0.0) {
                        var extraC2 = 28.0 + Math.min(1.0, (tabs.pos - tabs.maxIdx) / edgeLim) * 44.0
                        fP -= tabs.posVel * extraC2
                        tabs.breathVel -= Math.min(Math.abs(tabs.posVel), 6.5) * 0.55 * h
                    }

                    tabs.posVel += fP * h
                    tabs.pos += tabs.posVel * h

                    if (tabs.pos < -edgeLim * 1.18) {
                        tabs.pos = -edgeLim * 1.18
                        if (tabs.posVel < 0.0) tabs.posVel = 0.0
                    } else if (tabs.pos > tabs.maxIdx + edgeLim * 1.18) {
                        tabs.pos = tabs.maxIdx + edgeLim * 1.18
                        if (tabs.posVel > 0.0) tabs.posVel = 0.0
                    }

                    // Fire crisp landing squash at the exact moment a gliding droplet reaches its destination!
                    if (tabs.arrivalArmed && Math.abs(tabs.targetPos - tabs.pos) < 0.08) {
                        tabs.arrivalArmed = false
                        var arrivalMom = tabs.clampVal(Math.abs(tabs.posVel) * 0.16 + Math.abs(tabs.tailVel) * 0.12, 0.45, 1.20)
                        tabs.breathVel -= arrivalMom * 1.35
                    }
                }

                // Mass 1: Elastic trailing jelly mass (zeta = 0.45 -> rich elongation during drag/flight + landing overshoot squash!)
                var fT = (tabs.pos - tabs.tailPos) * 135.0 - tabs.tailVel * 10.6
                tabs.tailVel += fT * h
                tabs.tailPos += tabs.tailVel * h

                // Mass 2: Velvety under-damped jelly breath oscillator (zeta = 0.34 -> ~520ms organic settle!)
                var fB = -tabs.breath * 108.0 - tabs.breathVel * 7.0
                tabs.breathVel += fB * h
                tabs.breath += tabs.breathVel * h
            }

            var instVel = (tabs.pos - tabs.prevLeadPos) / dt
            var oldVel = tabs.leadVel
            tabs.leadVel = tabs.leadVel * 0.60 + instVel * 0.40
            var instAcc = (tabs.leadVel - oldVel) / dt
            tabs.leadAccel = tabs.leadAccel * 0.68 + tabs.clampVal(instAcc, -55.0, 55.0) * 0.32
            tabs.prevLeadPos = tabs.pos

            var tBlend = tabs.clampVal(1.0 - Math.exp(-dt * 18.0), 0.0, 1.0)
            tabs.smoothEdgeTension += (tabs.edgeTension - tabs.smoothEdgeTension) * tBlend

            if (tabs.springActive && Math.abs(tabs.targetPos - tabs.pos) < 0.0015 && Math.abs(tabs.posVel) < 0.008) {
                tabs.pos = tabs.targetPos
                tabs.posVel = 0.0
                tabs.springActive = false
                tabs.chaseMode = false
                tabs.arrivalArmed = false
            }

            tabs.updateJellyOutputs()

            var settled = !tabs.springActive &&
                !tabs.dragging &&
                Math.abs(tabs.pos - tabs.tailPos) < 0.0008 &&
                Math.abs(tabs.tailVel) < 0.004 &&
                Math.abs(tabs.breath) < 0.0008 &&
                Math.abs(tabs.breathVel) < 0.004 &&
                Math.abs(tabs.leadVel) < 0.02 &&
                Math.abs(tabs.leadAccel) < 0.15 &&
                Math.abs(tabs.edgeTension) < 0.001 &&
                Math.abs(tabs.smoothEdgeTension) < 0.002
            if (settled) {
                tabs.tailPos = tabs.pos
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
                            anchors { fill: parent; leftMargin: 6; rightMargin: 6 }
                            horizontalAlignment: Text.AlignHCenter
                            text: modelData
                            size: 12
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

        // Layer 1: Resting Active Capsule Thumb (inherits full jelly squash & rebound seamlessly through dissolve!)
        Item {
            id: restingThumb
            readonly property real restAlpha: tabs.clampVal(1.0 - tabs.lensVal * 1.15, 0.0, 1.0)
            readonly property real rPos: tabs.clampVal(tabs.pos, -0.07, tabs.maxIdx + 0.07)
            readonly property real rawW: tabs.segW * tabs.restScaleX
            readonly property real rawH: tabs.innerH * tabs.restScaleY
            readonly property real cx: (rPos + 0.5) * tabs.segW + tabs.restLagPx * 0.55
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
                anchors.topMargin: 1; anchors.bottomMargin: -1
                radius: height / 2
                color: ink.shadow
                opacity: 0.68
            }
            Rectangle {
                anchors.fill: parent
                radius: height / 2
                color: ink.dark ? "#3b3c46" : "#ffffff"
                border.width: 1
                border.color: ink.dark ? "#30ffffff" : "#180c1425"
                Rectangle {
                    anchors {
                        left: parent.left; right: parent.right; top: parent.top
                        leftMargin: Math.min(parent.width * 0.35, parent.height / 2)
                        rightMargin: Math.min(parent.width * 0.35, parent.height / 2)
                        topMargin: 1
                    }
                    height: 1
                    color: ink.rimLight
                    opacity: ink.dark ? 0.35 : 0.75
                }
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
                        anchors { fill: parent; leftMargin: 6; rightMargin: 6 }
                        horizontalAlignment: Text.AlignHCenter
                        text: modelData
                        size: 12
                        font.weight: isActive ? Font.DemiBold : Font.Medium
                        color: isActive ? ink.title : ink.secondary
                    }
                }
            }
        }

        // Layer 3: Geometry-Native Optical Liquid Glass Droplet (1:1 Mobile Proportions + Symmetric Unclipped Jelly!)
        Item {
            id: dropletWrap
            readonly property real rawT: tabs.clampVal(tabs.lensVal, 0.0, 1.0)
            readonly property real popT: ink.reduced ? rawT : tabs.easeOutBack(rawT)
            readonly property real limitIdx: tabs.clampVal(tabs.maxRubberBandPx / Math.max(tabs.segW, 1.0), 0.04, 0.09)
            readonly property real clampedPos: tabs.clampVal(tabs.pos, -limitIdx * 1.15, tabs.maxIdx + limitIdx * 1.15)
            readonly property real baseW: tabs.segW + Math.min(14.0, tabs.segW * 0.14) * popT
            readonly property real baseH: tabs.innerH + 15.0 * popT
            readonly property real dropW: Math.min(tabs.innerW + 26.0, baseW * tabs.jellyScaleX)
            readonly property real dropH: baseH * tabs.jellyScaleY
            readonly property real centerX: (clampedPos + 0.5) * tabs.segW + tabs.jellyLagPx * 0.90
            visible: rawT > 0.01 && tabs.labels.length > 0
            z: 99
            // Generous 16px soft bleed envelope (matches ArenaPage Flickable 19px unclipped margin -> symmetric jelly with ZERO slice-off!)
            x: tabs.clampVal(centerX - dropW * 0.5, -16.0, tabs.innerW + 16.0 - dropW)
            y: (tabs.innerH - dropH) * 0.5
            width: dropW
            height: dropH

            ShaderEffect {
                anchors.fill: parent
                visible: tabs.useShader
                property vector2d dropletSize: Qt.vector2d(width, height)
                property vector2d dropletInPill: Qt.vector2d(dropletWrap.x, dropletWrap.y)
                property vector2d pillSize: Qt.vector2d(trackArea.width, trackArea.height)
                property vector4d pillBg: Qt.vector4d(ink.base.r, ink.base.g, ink.base.b, ink.dark ? 0.45 : 0.25)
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
            tabs.triggerImpact(0.75)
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
                // If user paused briefly (>85ms) before lifting finger/mouse, decay stale velocity cleanly
                var samples = tabs._velSamples
                if (samples.length > 0 && (Date.now() - samples[samples.length - 1].t) > 85) {
                    tabs.dragVelPx = 0.0
                }
                var finalPos = tabs.chaseMode ? tabs.targetPos : tabs.pos
                var flingVel = tabs.clampVal(tabs.dragVelPx / Math.max(tabs.segW, 1.0), -8.2, 8.2)
                var projected = Math.abs(flingVel) > 2.0 ? (finalPos + flingVel * 0.06) : finalPos
                var snapIdx = tabs.clampVal(Math.round(projected), 0, tabs.count - 1)
                var launchVel = (tabs.springActive && Math.abs(tabs.posVel) > Math.abs(flingVel)) ? tabs.posVel : flingVel
                tabs.dragging = false
                tabs.chaseMode = false
                // Immediate release squish if already near destination; far flights fire crisp impact on arrival!
                if (Math.abs(snapIdx - tabs.pos) <= 0.22) {
                    tabs.triggerImpact(1.05)
                }
                tabs._suppressExternalGlide = true
                if (snapIdx !== tabs.current) {
                    tabs.chosen(snapIdx)
                }
                tabs._suppressExternalGlide = false
                tabs.glideTo(snapIdx, false, launchVel)
                tabs.scheduleSettle(120)
            } else {
                var idx = tabs.clampVal(Math.floor((mouse.x - tabs.pad) / Math.max(tabs.segW, 1.0)), 0, tabs.count - 1)
                tabs.chaseMode = false
                if (Math.abs(idx - tabs.pos) <= 0.22) {
                    tabs.triggerImpact(0.95)
                }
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
            tabs.chaseMode = false
            tabs.arrivalArmed = false
            tabs.dragGrabOffset = 0.0
            tabs.setEdgeTension(0.0)
            tabs.settleLens()
            tabs.glideTo(tabs.clampVal(tabs.current, 0, tabs.maxIdx), false, 0.0)
        }
    }
}
