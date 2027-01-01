import QtQuick
import QtQuick.Window

// Apple HIG 1:1 Optical Liquid Glass Segmented Slider (Calibrated to TianYuan Mobile)
// - Real GPU GLSL/HLSL `droplet_lens.frag.qsb` circular-dome Snell refraction + pearlescent RGB rim fringes
// - Critically-tuned Apple Fluid Spring (zeta ~ 0.88): silky single-settle landing, ZERO rapid edge oscillation!
// - Boundary velocity guard: flicking toward an edge NEVER rebounds wildly off the border
// - Exact mobile crystal droplet proportion (+16% width / +15px height) safely bounded inside card margins (zero clipping!)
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
    readonly property real maxRubberBandPx: 3.0
    readonly property bool useShader: !ink.opaque && GraphicsInfo.api !== GraphicsInfo.Software

    // Lift z while droplet blooms/drags so crystal overhang floats cleanly above neighboring rows
    z: (lensVal > 0.01 || dragging || pointerDown) ? 40 : 0
    clip: false
    implicitHeight: 36
    implicitWidth: Math.max(100, count * 76)
    color: ink.wash
    radius: height / 2
    border.width: 1
    border.color: ink.hair

    // ---- Physics & Gesture State (Critically-Tuned Apple Fluid Damping — ZERO Multi-Bounce!) ----
    property real pos: Math.max(0, Math.min(maxIdx, current))
    property real posVel: 0.0
    property real targetPos: Math.max(0, Math.min(maxIdx, current))
    property bool springActive: false
    property bool chaseMode: false

    // Mass 1 (Elastic trailing mass, zeta=0.85) & Mass 2 (Velvety breath oscillator, zeta=0.76)
    property real tailPos: Math.max(0, Math.min(maxIdx, current))
    property real tailVel: 0.0
    property real prevLeadPos: Math.max(0, Math.min(maxIdx, current))
    property real leadVel: 0.0
    property real leadAccel: 0.0
    property real breath: 0.0
    property real breathVel: 0.0
    property real edgeTension: 0.0
    property real smoothEdgeTension: 0.0

    // Computed area-preserving geometric deformation (ZERO skewX shearing!)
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
    property real lastMoveX: 0.0
    property real lastMoveMs: 0.0
    property real dragVelPx: 0.0
    property bool _initialized: false
    property bool _suppressExternalGlide: false

    function clampVal(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v) }

    function easeOutBack(t) {
        var s = 1.35
        var u = t - 1.0
        return 1.0 + u * u * ((s + 1.0) * u + s)
    }

    function rubberBand(raw, mx, lim) {
        var coeff = 0.45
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

    function updateJellyOutputs() {
        if (ink.reduced) {
            jellyScaleX = 1.0; jellyScaleY = 1.0; jellyLagPx = 0.0
            restScaleX = 1.0; restScaleY = 1.0; restLagPx = 0.0
            return
        }
        var lag = pos - tailPos
        function evalGeom(gain) {
            var lagStretch = clampVal(Math.abs(lag) * 0.20 * gain, 0.0, 0.11)
            var velStretch = clampVal(Math.min(Math.abs(tailVel), 8.0) * 0.005 * gain, 0.0, 0.04)
            var accelKick = clampVal(Math.min(Math.abs(leadAccel), 30.0) * 0.0005 * gain, 0.0, 0.02)
            var edgeStretch = clampVal(Math.abs(smoothEdgeTension) * 0.055 * gain, 0.0, 0.055)
            var breathWobble = clampVal(breath * 0.45 * gain, -0.05, 0.065)
            var stretch = clampVal(lagStretch + velStretch + accelKick + edgeStretch + breathWobble, -0.05, 0.14)
            var sx = 1.0 + stretch
            var sy = clampVal(1.0 / Math.pow(sx, 0.54), 0.91, 1.04)
            var lagPx = clampVal(-lag * 3.6 * gain, -4.5, 4.5)
            return [sx, sy, lagPx]
        }
        var gDrop = evalGeom(0.92)
        jellyScaleX = gDrop[0]; jellyScaleY = gDrop[1]; jellyLagPx = gDrop[2]
        var gRest = evalGeom(0.55)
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
        var momentum = clampVal(Math.abs(pos - tailPos) * 0.95 + Math.abs(tailVel) * 0.08, 0.28, 0.90)
        breathVel -= momentum * strength * 0.95
        ensurePhysicsRunning()
    }

    function setEdgeTension(t) {
        var clamped = clampVal(t, -1.0, 1.0)
        if (Math.abs(edgeTension) > 0.12 && clamped === 0.0) {
            breathVel -= clampVal(Math.abs(edgeTension), 0.15, 0.75) * 0.55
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
        lensAnim.duration = 360
        lensAnim.start()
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
            settleTimer.interval = 310
            settleTimer.restart()
        } else if (!dragging && !pointerDown && (lensVal > 0.0 || lensAnim.running)) {
            if (!settleTimer.running) {
                settleTimer.interval = 240
                settleTimer.restart()
            }
        }
        if (ink.reduced) {
            pos = dest; tailPos = dest; prevLeadPos = dest; posVel = 0; tailVel = 0
            springActive = false; chaseMode = false
            updateJellyOutputs()
            return
        }
        var v = (initVel !== undefined && initVel !== null) ? initVel : posVel
        // Boundary velocity guard: NEVER launch momentum deeper into left (0) or right (maxIdx) wall!
        if (dest <= 0.0 && v < 0.0) v = 0.0
        if (dest >= maxIdx && v > 0.0) v = 0.0
        posVel = clampVal(v, -6.5, 6.5)
        targetPos = dest
        chaseMode = false
        springActive = true
        ensurePhysicsRunning()
    }

    function handleDragX(localX) {
        if (innerW <= 0 || count <= 1) return
        var limitIdx = clampVal(maxRubberBandPx / Math.max(segW, 1.0), 0.02, 0.05)
        var raw = ((localX - pad) - segW * 0.5) / segW - dragGrabOffset
        dragGrabOffset *= 0.88

        var mapped = rubberBand(raw, maxIdx, limitIdx)
        var edgePull = raw < 0.0 ? clampVal(raw, -1.0, 0.0) : (raw > maxIdx ? clampVal(raw - maxIdx, 0.0, 1.0) : 0.0)
        setEdgeTension(edgePull)

        if (Math.abs(mapped - pos) > 0.16) {
            chaseTarget(mapped)
        } else {
            chaseMode = false
            springActive = false
            pos = mapped
            posVel = 0.0
            var ev = clampVal(dragVelPx / Math.max(segW, 1.0), -10.0, 10.0)
            if (Math.abs(ev) > 0.05) leadVel = leadVel * 0.65 + ev * 0.35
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

    // Native VSync Critically-Tuned Apple Fluid Physics Integrator (4x sub-stepping -> zero overshoot jitter!)
    FrameAnimation {
        id: physicsTick
        running: false
        onTriggered: {
            var dt = tabs.clampVal(frameTime, 0.002, 0.033)
            var subSteps = 4
            var h = dt / subSteps
            for (var s = 0; s < subSteps; s++) {
                if (tabs.springActive) {
                    // Near-critically damped Apple spring (zeta = 0.88 glide / 0.90 chase): smooth single settle, ZERO multi-bounce!
                    var kP = tabs.chaseMode ? 360.0 : 280.0
                    var cP = tabs.chaseMode ? 34.2 : 29.5
                    var fP = (tabs.targetPos - tabs.pos) * kP - tabs.posVel * cP
                    tabs.posVel += fP * h
                    tabs.pos += tabs.posVel * h
                }
                // Trailing jelly mass (zeta = 0.85): silky stretch during glide, zero wobble oscillation
                var fT = (tabs.pos - tabs.tailPos) * 210.0 - tabs.tailVel * 24.6
                tabs.tailVel += fT * h
                tabs.tailPos += tabs.tailVel * h

                // Velvety breath oscillator (zeta = 0.76): one gentle squash-rebound, zero chatter
                var fB = -tabs.breath * 150.0 - tabs.breathVel * 18.6
                tabs.breathVel += fB * h
                tabs.breath += tabs.breathVel * h
            }

            var instVel = (tabs.pos - tabs.prevLeadPos) / dt
            var oldVel = tabs.leadVel
            tabs.leadVel = tabs.leadVel * 0.72 + instVel * 0.28
            var instAcc = (tabs.leadVel - oldVel) / dt
            tabs.leadAccel = tabs.leadAccel * 0.78 + instAcc * 0.22
            tabs.prevLeadPos = tabs.pos

            var tBlend = tabs.clampVal(1.0 - Math.exp(-dt * 18.0), 0.0, 1.0)
            tabs.smoothEdgeTension += (tabs.edgeTension - tabs.smoothEdgeTension) * tBlend

            if (tabs.springActive && Math.abs(tabs.targetPos - tabs.pos) < 0.0015 && Math.abs(tabs.posVel) < 0.008) {
                tabs.pos = tabs.targetPos
                tabs.posVel = 0.0
                tabs.springActive = false
                tabs.chaseMode = false
            }

            tabs.updateJellyOutputs()

            var settled = !tabs.springActive &&
                !tabs.dragging &&
                Math.abs(tabs.pos - tabs.tailPos) < 0.001 &&
                Math.abs(tabs.tailVel) < 0.005 &&
                Math.abs(tabs.breath) < 0.001 &&
                Math.abs(tabs.breathVel) < 0.005 &&
                Math.abs(tabs.leadVel) < 0.02 &&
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

        // Hidden HiDPI Crisp Active-Labels Strip for GPU Shader Refraction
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

        // Layer 1: Resting Active Capsule Thumb (softly squishes inside track when rebounding!)
        Item {
            id: restingThumb
            readonly property real restAlpha: tabs.clampVal(1.0 - tabs.lensVal * 1.15, 0.0, 1.0)
            readonly property real rPos: tabs.clampVal(tabs.pos, -0.05, tabs.maxIdx + 0.05)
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

        // Layer 2: Base Option Labels (suppresses active highlight while crystal droplet glides over!)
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

        // Layer 3: Geometry-Native Optical Liquid Glass Droplet (1:1 Mobile Proportions + Safe Panel Bounds!)
        Item {
            id: dropletWrap
            readonly property real rawT: tabs.clampVal(tabs.lensVal, 0.0, 1.0)
            readonly property real popT: ink.reduced ? rawT : tabs.easeOutBack(rawT)
            readonly property real limitIdx: tabs.clampVal(tabs.maxRubberBandPx / Math.max(tabs.segW, 1.0), 0.02, 0.05)
            readonly property real clampedPos: tabs.clampVal(tabs.pos, -limitIdx, tabs.maxIdx + limitIdx)
            readonly property real baseW: tabs.segW + Math.min(18.0, tabs.segW * 0.16) * popT
            readonly property real baseH: tabs.innerH + 14.5 * popT
            readonly property real dropW: Math.min(tabs.innerW + 16.0, baseW * tabs.jellyScaleX)
            readonly property real dropH: baseH * tabs.jellyScaleY
            readonly property real centerX: (clampedPos + 0.5) * tabs.segW + tabs.jellyLagPx * 0.75
            visible: rawT > 0.01 && tabs.labels.length > 0
            z: 99
            // Safe -9px..+9px overhang: matches juicy 16% mobile crystal droplet while NEVER hitting the 12px Flickable clip!
            x: tabs.clampVal(centerX - dropW * 0.5, -9.0, tabs.innerW + 9.0 - dropW)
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

    // ---- Unified Touch/Mouse Gesture Layer (Click + Drag + Magnetic Far-Press + Clean Commit) ----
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
            tabs.lastMoveX = mouse.x
            tabs.lastMoveMs = Date.now()
            tabs.dragVelPx = 0.0
            tabs.dragGrabOffset = 0.0
            tabs.resetTracking(tabs.pos)
            tabs.triggerImpact(0.55)
            activeLabelsSrc.scheduleUpdate()
            tabs.bloomLens()
            var pressedIdx = tabs.clampVal(Math.floor((mouse.x - tabs.pad) / Math.max(tabs.segW, 1.0)), 0, tabs.count - 1)
            if (Math.abs(pressedIdx - tabs.pos) > 0.06) {
                tabs.chaseTarget(pressedIdx)
            }
        }

        onPositionChanged: function(mouse) {
            if (!tabs.pointerDown) return
            var now = Date.now()
            var dtMs = Math.max(4, now - tabs.lastMoveMs)
            var instPxVel = ((mouse.x - tabs.lastMoveX) * 1000.0) / dtMs
            tabs.dragVelPx = tabs.dragVelPx * 0.60 + instPxVel * 0.40
            tabs.lastMoveX = mouse.x
            tabs.lastMoveMs = now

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
                var finalPos = tabs.chaseMode ? tabs.targetPos : tabs.pos
                var flingVel = tabs.clampVal(tabs.dragVelPx / Math.max(tabs.segW, 1.0), -6.5, 6.5)
                var projected = Math.abs(flingVel) > 2.2 ? (finalPos + flingVel * 0.05) : finalPos
                var snapIdx = tabs.clampVal(Math.round(projected), 0, tabs.count - 1)
                var launchVel = (tabs.springActive && Math.abs(tabs.posVel) > Math.abs(flingVel)) ? tabs.posVel : flingVel
                tabs.dragging = false
                tabs.chaseMode = false
                tabs.triggerImpact(0.75)
                tabs._suppressExternalGlide = true
                if (snapIdx !== tabs.current) {
                    tabs.chosen(snapIdx)
                }
                tabs._suppressExternalGlide = false
                tabs.glideTo(snapIdx, false, launchVel)
                tabs.settleLens()
            } else {
                var idx = tabs.clampVal(Math.floor((mouse.x - tabs.pad) / Math.max(tabs.segW, 1.0)), 0, tabs.count - 1)
                tabs.chaseMode = false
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
            tabs.dragGrabOffset = 0.0
            tabs.setEdgeTension(0.0)
            tabs.settleLens()
            tabs.glideTo(tabs.clampVal(tabs.current, 0, tabs.maxIdx), false, 0.0)
        }
    }
}
