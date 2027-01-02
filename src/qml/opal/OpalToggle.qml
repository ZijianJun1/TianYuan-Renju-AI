import QtQuick
import QtQuick.Controls
import QtQuick.Window

// 1:1 Direct Port of TianYuan Mobile Analytical `SpringSimulation` + `LiquidJellyController` Optical Liquid Glass Switch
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

    // Exact Analytical Flutter SpringSimulation state
    property real pos: checked ? 1.0 : 0.0
    property real posVel: 0.0
    property bool springActive: false
    property real springStart: 0.0
    property real springTarget: checked ? 1.0 : 0.0
    property real springInitVel: 0.0
    property real springStartMs: 0.0

    // Exact Mobile LiquidJellyController two-mass state
    property real tailPos: checked ? 1.0 : 0.0
    property real tailVel: 0.0
    property real prevLeadPos: checked ? 1.0 : 0.0
    property real leadVel: 0.0
    property real leadAccel: 0.0
    property real breath: 0.0
    property real breathVel: 0.0
    property real edgeTension: 0.0
    property real smoothEdgeTension: 0.0
    property real _lastTickMs: 0.0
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
        var lim = 0.24
        var coeff = 0.55
        if (raw < 0.0) { var oL = -raw; return -(oL * coeff * lim) / (lim + oL * coeff) }
        if (raw > 1.0) { var oR = raw - 1.0; return 1.0 + (oR * coeff * lim) / (lim + oR * coeff) }
        return raw
    }

    function ensureTicking() {
        if (!swPhysics.running) {
            _lastTickMs = Date.now()
            swPhysics.start()
        }
    }

    function evalSpring(tSec) {
        // Exact analytical single-arrival fluid spring (m=1.15, k=205, c=21.8 -> zeta=0.71, ZERO edge chatter!)
        var m = 1.15, k = 205.0, c = 21.8
        var d0 = springStart - springTarget
        var v0 = springInitVel
        var r = -c / (2.0 * m)
        var w = Math.sqrt(4.0 * m * k - c * c) / (2.0 * m)
        var c1 = d0
        var c2 = (v0 - r * c1) / w
        var er = Math.exp(r * tSec)
        var cosW = Math.cos(w * tSec)
        var sinW = Math.sin(w * tSec)
        return [
            springTarget + er * (c1 * cosW + c2 * sinW),
            er * ((r * c1 + w * c2) * cosW + (r * c2 - w * c1) * sinW)
        ]
    }

    function updateGeom() {
        if (ink.reduced) { jellyScaleX = 1.0; jellyScaleY = 1.0; return }
        var lag = pos - tailPos
        var tensionBlend = 0.25 + 0.75 * smoothTanh((lag * tailVel) * 4.5)
        var signedAccel = leadAccel * smoothTanh(leadVel * 1.4)
        var lagStretch = clampVal(Math.abs(lag) * tensionBlend * 0.28, -0.075, 0.135)
        var velStretch = clampVal(Math.min(Math.abs(tailVel), 10.0) * 0.0075, 0.0, 0.055)
        var accelKick = clampVal(clampVal(signedAccel, -50.0, 50.0) * 0.0013, -0.048, 0.048)
        var edgeSquish = clampVal(-Math.abs(smoothEdgeTension) * 0.065, -0.065, 0.0)
        var breathWobble = clampVal(breath * 0.68, -0.095, 0.10)
        var stretch = clampVal(lagStretch + velStretch + accelKick + edgeSquish + breathWobble, -0.10, 0.20)
        jellyScaleX = 1.0 + stretch
        jellyScaleY = clampVal(1.0 / Math.pow(jellyScaleX, 0.56), 0.89, 1.07)
    }

    function bloomLens() {
        swSettleTimer.stop()
        swLensAnim.stop()
        if (ink.reduced) { lensVal = 1.0; return }
        swLensAnim.to = 1.0; swLensAnim.duration = 230; swLensAnim.start()
    }

    function settleLens() {
        swSettleTimer.stop()
        swLensAnim.stop()
        if (ink.reduced) { lensVal = 0.0; return }
        swLensAnim.to = 0.0; swLensAnim.duration = 360; swLensAnim.start()
    }

    function glideTo(dest, withBloom) {
        springTarget = dest
        if (ink.reduced) {
            pos = dest; tailPos = dest; prevLeadPos = dest; posVel = 0; tailVel = 0; springActive = false
            updateGeom()
            return
        }
        springStart = pos
        springInitVel = posVel
        springStartMs = Date.now()
        springActive = true
        ensureTicking()
        if (withBloom) {
            bloomLens()
            swSettleTimer.restart()
        }
    }

    Component.onCompleted: {
        pos = checked ? 1.0 : 0.0
        springTarget = pos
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
            var now = Date.now()
            var dt = toggle._lastTickMs > 0 ? toggle.clampVal((now - toggle._lastTickMs) / 1000.0, 0.002, 0.033) : 0.016
            toggle._lastTickMs = now
            if (toggle.springActive) {
                var res = toggle.evalSpring(Math.max(0.0, (now - toggle.springStartMs) / 1000.0))
                toggle.pos = res[0]
                toggle.posVel = res[1]
                if (Math.abs(toggle.springTarget - toggle.pos) < 0.001 && Math.abs(toggle.posVel) < 0.005) {
                    toggle.pos = toggle.springTarget; toggle.posVel = 0; toggle.springActive = false
                }
            }
            var h = dt * 0.25
            for (var s = 0; s < 4; s++) {
                var fT = (toggle.pos - toggle.tailPos) * 165.0 - toggle.tailVel * 12.2
                toggle.tailVel += fT * h
                toggle.tailPos += toggle.tailVel * h
                var fB = -toggle.breath * 115.0 - toggle.breathVel * 7.6
                toggle.breathVel += fB * h
                toggle.breath += toggle.breathVel * h
            }
            var iv = (toggle.pos - toggle.prevLeadPos) / dt
            var ov = toggle.leadVel
            toggle.leadVel = toggle.leadVel * 0.72 + iv * 0.28
            toggle.leadAccel = toggle.leadAccel * 0.78 + ((toggle.leadVel - ov) / dt) * 0.22
            toggle.prevLeadPos = toggle.pos

            var tb = toggle.clampVal(1.0 - Math.exp(-dt * 18.0), 0.0, 1.0)
            toggle.smoothEdgeTension += (toggle.edgeTension - toggle.smoothEdgeTension) * tb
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

        Item {
            id: swThumbRoot
            readonly property real rawT: toggle.clampVal(toggle.lensVal, 0.0, 1.0)
            readonly property real popT: ink.reduced ? rawT : toggle.easeOutBack(rawT)
            readonly property real restAlpha: toggle.clampVal(1.0 - rawT * 1.15, 0.0, 1.0)
            readonly property real baseW: toggle.restThumbW + 12.0 * popT
            readonly property real baseH: toggle.restThumbH + 7.5 * popT
            readonly property real dropW: baseW * toggle.jellyScaleX
            readonly property real dropH: baseH * toggle.jellyScaleY
            readonly property real centerX: toggle.pad + toggle.restThumbW * 0.5 + toggle.clampVal(toggle.pos, -0.24, 1.24) * toggle.travelW

            x: centerX - width * 0.5
            y: (swTrackWrap.height - height) * 0.5
            width: dropW
            height: dropH

            Item {
                anchors.centerIn: parent
                width: toggle.restThumbW * (1.0 + (toggle.jellyScaleX - 1.0) * 0.62)
                height: toggle.restThumbH * (1.0 + (toggle.jellyScaleY - 1.0) * 0.62)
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
            toggle.breathVel -= 0.70
            toggle.ensureTicking()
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
                toggle.ensureTicking()
            }
        }
        onReleased: function(mouse) {
            var wasDragging = toggle.dragging
            toggle.pointerDown = false
            toggle.dragging = false
            toggle.edgeTension = 0.0
            toggle.breathVel -= 0.90
            if (wasDragging) {
                var wantOn = toggle.pos >= 0.5
                toggle._suppressExternalGlide = true
                if (wantOn !== toggle.checked) toggle.clicked()
                toggle._suppressExternalGlide = false
                toggle.glideTo(wantOn ? 1.0 : 0.0, false)
                toggle.settleLens()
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
