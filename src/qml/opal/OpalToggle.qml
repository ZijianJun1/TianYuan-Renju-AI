import QtQuick
import QtQuick.Controls
import QtQuick.Window

// Apple HIG Optical Liquid Glass Switch (Drag + Click + Two-Mass Jelly + Signed Acceleration + GPU `droplet_lens.frag.qsb`)
AbstractButton {
    id: toggle
    checkable: true
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    implicitWidth: 46
    implicitHeight: 26
    Accessible.role: Accessible.CheckBox
    Accessible.checked: checked
    opacity: enabled ? 1.0 : 0.44
    z: (lensVal > 0.01 || dragging || pointerDown) ? 35 : 0
    clip: false
    Keys.onReturnPressed: click()

    readonly property bool useShader: !ink.opaque && GraphicsInfo.api !== GraphicsInfo.Software
    readonly property real pad: 2.5
    readonly property real restThumbW: 21.0
    readonly property real restThumbH: 21.0
    readonly property real travelW: Math.max(1.0, width - pad * 2.0 - restThumbW)

    property real pos: checked ? 1.0 : 0.0
    property real posVel: 0.0
    property real targetPos: checked ? 1.0 : 0.0
    property bool springActive: false
    property bool arrivalArmed: false

    property real tailPos: checked ? 1.0 : 0.0
    property real tailVel: 0.0
    property real prevLeadPos: checked ? 1.0 : 0.0
    property real leadVel: 0.0
    property real leadAccel: 0.0
    property real breath: 0.0
    property real breathVel: 0.0
    property real edgeTension: 0.0
    property real smoothEdgeTension: 0.0
    property real jellyScaleX: 1.0
    property real jellyScaleY: 1.0
    property real lensVal: 0.0

    property bool pointerDown: false
    property bool dragging: false
    property real pressStartX: 0.0
    property bool _ready: false
    property bool _suppressExternalGlide: false

    function clampVal(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v) }
    function smoothTanh(x) { if (x > 6.0) return 1.0; if (x < -6.0) return -1.0; var e = Math.exp(2.0 * x); return (e - 1.0) / (e + 1.0) }
    function easeOutBack(t) { var s = 1.65; var u = t - 1.0; return 1.0 + u * u * ((s + 1.0) * u + s) }

    function rubberBand(raw) {
        var lim = 0.22
        var coeff = 0.52
        if (raw < 0.0) { var oL = -raw; return -(oL * coeff * lim) / (lim + oL * coeff) }
        if (raw > 1.0) { var oR = raw - 1.0; return 1.0 + (oR * coeff * lim) / (lim + oR * coeff) }
        return raw
    }

    function updateGeom() {
        if (ink.reduced) { jellyScaleX = 1.0; jellyScaleY = 1.0; return }
        var lag = pos - tailPos
        var tensionBlend = 0.22 + 0.78 * smoothTanh((lag * tailVel) * 4.5)
        var signedAccel = leadAccel * smoothTanh(leadVel * 1.4)
        var lagStretch = clampVal(Math.abs(lag) * tensionBlend * 0.30, -0.085, 0.145)
        var velStretch = clampVal(Math.min(Math.abs(tailVel), 10.0) * 0.0085, 0.0, 0.065)
        var accelKick = clampVal(clampVal(signedAccel, -55.0, 55.0) * 0.0014, -0.055, 0.055)
        var edgeStretch = clampVal(Math.abs(smoothEdgeTension) * 0.095, 0.0, 0.095)
        var breathWobble = clampVal(breath * 0.72, -0.105, 0.11)
        var stretch = clampVal(lagStretch + velStretch + accelKick + edgeStretch + breathWobble, -0.11, 0.22)
        jellyScaleX = 1.0 + stretch
        jellyScaleY = clampVal(1.0 / Math.pow(jellyScaleX, 0.58), 0.87, 1.08)
    }

    function bloomLens() {
        swSettleTimer.stop()
        swLensAnim.stop()
        if (ink.reduced) { lensVal = 1.0; return }
        swLensAnim.to = 1.0; swLensAnim.duration = 200; swLensAnim.start()
    }

    function settleLens() {
        swSettleTimer.stop()
        swLensAnim.stop()
        if (ink.reduced) { lensVal = 0.0; return }
        swLensAnim.to = 0.0; swLensAnim.duration = 380; swLensAnim.start()
    }

    function glideTo(dest, withBloom) {
        targetPos = dest
        if (ink.reduced) {
            pos = dest; tailPos = dest; prevLeadPos = dest; posVel = 0; tailVel = 0
            springActive = false; arrivalArmed = false
            updateGeom()
            return
        }
        arrivalArmed = Math.abs(dest - pos) > 0.20
        springActive = true
        if (!swPhysics.running) swPhysics.start()
        if (withBloom) {
            bloomLens()
            swSettleTimer.interval = 280
            swSettleTimer.restart()
        }
    }

    Component.onCompleted: {
        pos = checked ? 1.0 : 0.0
        targetPos = pos
        tailPos = pos
        prevLeadPos = pos
        _ready = true
    }

    onCheckedChanged: {
        if (!_ready || _suppressExternalGlide) return
        if (!dragging) glideTo(checked ? 1.0 : 0.0, true)
    }

    NumberAnimation {
        id: swLensAnim
        target: toggle
        property: "lensVal"
        easing.type: Easing.OutCubic
        onFinished: {
            if (toggle.lensVal >= 0.99 && !toggle.dragging && !toggle.pointerDown && !swSettleTimer.running) {
                toggle.settleLens()
            }
        }
    }

    Timer {
        id: swSettleTimer
        interval: 280
        repeat: false
        onTriggered: if (!toggle.dragging && !toggle.pointerDown) toggle.settleLens()
    }

    FrameAnimation {
        id: swPhysics
        running: false
        onTriggered: {
            var dt = toggle.clampVal(frameTime, 0.002, 0.033)
            var h = dt * 0.25
            for (var s = 0; s < 4; s++) {
                if (toggle.springActive) {
                    // Clean single-arrival position spring (zeta = 0.74 -> zero edge bounce)
                    var fP = (toggle.targetPos - toggle.pos) * 195.0 - toggle.posVel * 20.8
                    if (toggle.pos < 0.0 && toggle.posVel < 0.0) {
                        fP -= toggle.posVel * 36.0
                        toggle.breathVel -= Math.min(Math.abs(toggle.posVel), 6.0) * 0.50 * h
                    } else if (toggle.pos > 1.0 && toggle.posVel > 0.0) {
                        fP -= toggle.posVel * 36.0
                        toggle.breathVel -= Math.min(Math.abs(toggle.posVel), 6.0) * 0.50 * h
                    }
                    toggle.posVel += fP * h
                    toggle.pos += toggle.posVel * h
                    if (toggle.arrivalArmed && Math.abs(toggle.targetPos - toggle.pos) < 0.08) {
                        toggle.arrivalArmed = false
                        toggle.breathVel -= 1.15
                    }
                }
                // Lush two-mass jelly shape (tailPos zeta=0.45, breath zeta=0.34 -> ~520ms velvety settle!)
                var fT = (toggle.pos - toggle.tailPos) * 135.0 - toggle.tailVel * 10.6
                toggle.tailVel += fT * h
                toggle.tailPos += toggle.tailVel * h
                var fB = -toggle.breath * 108.0 - toggle.breathVel * 7.0
                toggle.breathVel += fB * h
                toggle.breath += toggle.breathVel * h
            }
            var iv = (toggle.pos - toggle.prevLeadPos) / dt
            var ov = toggle.leadVel
            toggle.leadVel = toggle.leadVel * 0.60 + iv * 0.40
            toggle.leadAccel = toggle.leadAccel * 0.68 + toggle.clampVal((toggle.leadVel - ov) / dt, -55.0, 55.0) * 0.32
            toggle.prevLeadPos = toggle.pos

            var tb = toggle.clampVal(1.0 - Math.exp(-dt * 18.0), 0.0, 1.0)
            toggle.smoothEdgeTension += (toggle.edgeTension - toggle.smoothEdgeTension) * tb
            if (toggle.springActive && Math.abs(toggle.targetPos - toggle.pos) < 0.0015 && Math.abs(toggle.posVel) < 0.008) {
                toggle.pos = toggle.targetPos; toggle.posVel = 0; toggle.springActive = false; toggle.arrivalArmed = false
            }
            toggle.updateGeom()
            var settled = !toggle.springActive && !toggle.dragging &&
                Math.abs(toggle.pos - toggle.tailPos) < 0.0008 &&
                Math.abs(toggle.tailVel) < 0.004 &&
                Math.abs(toggle.breath) < 0.0008 &&
                Math.abs(toggle.breathVel) < 0.004 &&
                Math.abs(toggle.leadVel) < 0.02 &&
                Math.abs(toggle.edgeTension) < 0.001 &&
                Math.abs(toggle.smoothEdgeTension) < 0.002
            if (settled) {
                toggle.tailPos = toggle.pos; toggle.tailVel = 0; toggle.breath = 0; toggle.breathVel = 0
                toggle.leadVel = 0; toggle.leadAccel = 0; toggle.edgeTension = 0; toggle.smoothEdgeTension = 0
                toggle.updateGeom()
                swPhysics.stop()
            }
        }
    }

    background: Item {
        id: swTrackWrap
        anchors.fill: parent
        clip: false

        Rectangle {
            id: track
            anchors.fill: parent
            radius: height / 2
            readonly property bool visualOn: toggle.dragging ? (toggle.pos >= 0.5) : toggle.checked
            color: visualOn
                   ? (toggle.pointerDown ? Qt.darker(ink.accent, 1.08) : toggle.hovered ? Qt.lighter(ink.accent, 1.06) : ink.accent)
                   : (toggle.hovered ? (ink.dark ? "#46464f" : "#c6cad6") : (ink.dark ? "#36363e" : "#d5d9e3"))
            border.width: toggle.visualFocus ? 2 : 1
            border.color: toggle.visualFocus ? ink.link : (visualOn ? Qt.alpha("#ffffff", 0.16) : ink.hair)
            Behavior on color { ColorAnimation { duration: ink.duration(160) } }
        }

        ShaderEffectSource {
            id: swTrackSrc
            sourceItem: track
            hideSource: false
            live: toggle.pointerDown || toggle.dragging || toggle.lensVal > 0.01
            smooth: true
            textureSize: Qt.size(
                Math.max(4, Math.ceil(track.width * Math.max(1.0, Screen.devicePixelRatio))),
                Math.max(4, Math.ceil(track.height * Math.max(1.0, Screen.devicePixelRatio)))
            )
        }

        // Thumb + Elevated Optical Liquid Glass Droplet
        Item {
            id: swThumbRoot
            readonly property real rawT: toggle.clampVal(toggle.lensVal, 0.0, 1.0)
            readonly property real popT: ink.reduced ? rawT : toggle.easeOutBack(rawT)
            readonly property real restAlpha: toggle.clampVal(1.0 - rawT * 1.15, 0.0, 1.0)
            readonly property real baseW: toggle.restThumbW + 12.0 * popT
            readonly property real baseH: toggle.restThumbH + 7.5 * popT
            readonly property real dropW: baseW * toggle.jellyScaleX
            readonly property real dropH: baseH * toggle.jellyScaleY
            readonly property real centerX: toggle.pad + toggle.restThumbW * 0.5 + toggle.clampVal(toggle.pos, -0.22, 1.22) * toggle.travelW

            x: centerX - width * 0.5
            y: (swTrackWrap.height - height) * 0.5
            width: dropW
            height: dropH

            // Resting crisp white pill
            Item {
                anchors.centerIn: parent
                width: toggle.restThumbW * (1.0 + (toggle.jellyScaleX - 1.0) * 0.78)
                height: toggle.restThumbH * (1.0 + (toggle.jellyScaleY - 1.0) * 0.78)
                visible: swThumbRoot.restAlpha > 0.01
                opacity: swThumbRoot.restAlpha
                Rectangle {
                    anchors.fill: parent
                    anchors.topMargin: 1; anchors.bottomMargin: -1
                    radius: height / 2
                    color: "#38000000"
                }
                Rectangle {
                    anchors.fill: parent
                    radius: height / 2
                    color: "#ffffff"
                    border.width: 0.5
                    border.color: "#18000000"
                }
            }

            // Elevated optical Liquid Glass droplet refracting the accent/track beneath!
            Item {
                anchors.fill: parent
                visible: swThumbRoot.rawT > 0.01
                ShaderEffect {
                    anchors.fill: parent
                    visible: toggle.useShader
                    property vector2d dropletSize: Qt.vector2d(width, height)
                    property vector2d dropletInPill: Qt.vector2d(swThumbRoot.x, swThumbRoot.y)
                    property vector2d pillSize: Qt.vector2d(track.width, track.height)
                    property vector4d pillBg: Qt.vector4d(0, 0, 0, 0)
                    property real darkMode: ink.dark ? 1.0 : 0.0
                    property real intensity: swThumbRoot.rawT
                    property real pillOpacity: 0.0
                    property variant activeLabels: swTrackSrc
                    fragmentShader: "droplet_lens.frag.qsb"
                }
                Rectangle {
                    anchors.fill: parent
                    visible: !toggle.useShader
                    radius: height / 2
                    color: Qt.rgba(1, 1, 1, 0.28 * swThumbRoot.rawT)
                    border.width: 1
                    border.color: Qt.rgba(1, 1, 1, 0.55 * swThumbRoot.rawT)
                }
            }
        }
    }

    contentItem: MouseArea {
        anchors.fill: parent
        preventStealing: true
        cursorShape: Qt.PointingHandCursor
        onPressed: function(mouse) {
            toggle.pointerDown = true
            toggle.dragging = false
            toggle.pressStartX = mouse.x
            toggle.prevLeadPos = toggle.pos
            toggle.breathVel -= 0.85
            if (!swPhysics.running) swPhysics.start()
            toggle.bloomLens()
        }
        onPositionChanged: function(mouse) {
            if (!toggle.pointerDown) return
            if (!toggle.dragging && Math.abs(mouse.x - toggle.pressStartX) > 3.5) {
                toggle.dragging = true
                toggle.springActive = false
            }
            if (toggle.dragging) {
                var raw = (mouse.x - toggle.pad - toggle.restThumbW * 0.5) / toggle.travelW
                toggle.pos = toggle.rubberBand(raw)
                var ep = raw < 0.0 ? toggle.clampVal(raw, -1.0, 0.0) : (raw > 1.0 ? toggle.clampVal(raw - 1.0, 0.0, 1.0) : 0.0)
                toggle.edgeTension = ep
                if (!swPhysics.running) swPhysics.start()
            }
        }
        onReleased: function(mouse) {
            var wasDragging = toggle.dragging
            toggle.pointerDown = false
            toggle.dragging = false
            toggle.edgeTension = 0.0
            if (wasDragging) {
                var wantOn = toggle.pos >= 0.5
                toggle._suppressExternalGlide = true
                if (wantOn !== toggle.checked) toggle.clicked()
                toggle._suppressExternalGlide = false
                if (Math.abs((wantOn ? 1.0 : 0.0) - toggle.pos) <= 0.20) {
                    toggle.breathVel -= 1.10
                }
                toggle.glideTo(wantOn ? 1.0 : 0.0, false)
                swSettleTimer.interval = 95
                swSettleTimer.restart()
            } else {
                toggle._suppressExternalGlide = true
                toggle.clicked()
                toggle._suppressExternalGlide = false
                toggle.glideTo(toggle.checked ? 1.0 : 0.0, true)
            }
        }
        onCanceled: {
            toggle.pointerDown = false
            toggle.dragging = false
            toggle.edgeTension = 0.0
            toggle.settleLens()
            toggle.glideTo(toggle.checked ? 1.0 : 0.0, false)
        }
    }
}
