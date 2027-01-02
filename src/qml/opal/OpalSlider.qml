import QtQuick
import QtQuick.Controls
import QtQuick.Window

// 1:1 Direct Port of TianYuan Mobile `LiquidJellyController` Continuous Optical Liquid Glass Slider
Slider {
    id: sl
    implicitHeight: 32
    leftPadding: 0
    rightPadding: 0
    hoverEnabled: true
    z: (lensVal > 0.01 || pressed) ? 35 : 0
    clip: false

    readonly property bool useShader: !ink.opaque && GraphicsInfo.api !== GraphicsInfo.Software
    property real lensVal: 0.0

    // Exact Mobile `LiquidJellyController` Two-Mass State (`kTrail=195, cTrail=14.2`, `kBreath=128, cBreath=9.0`)
    property real leadPos: visualPosition
    property real tailPos: visualPosition
    property real tailVel: 0.0
    property real prevLeadPos: visualPosition
    property real leadVel: 0.0
    property real leadAccel: 0.0
    property real breath: 0.0
    property real breathVel: 0.0
    property real _lastTickMs: 0.0
    property real jellyScaleX: 1.0
    property real jellyScaleY: 1.0
    property real jellyLagPx: 0.0

    function clampVal(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v) }
    function smoothTanh(x) { if (x > 6.0) return 1.0; if (x < -6.0) return -1.0; var e = Math.exp(2.0 * x); return (e - 1.0) / (e + 1.0) }
    function easeOutBack(t) { var s = 1.65; var u = t - 1.0; return 1.0 + u * u * ((s + 1.0) * u + s) }

    function ensureTicking() {
        if (!slPhysics.running) {
            _lastTickMs = Date.now()
            slPhysics.start()
        }
    }

    function updateGeom() {
        if (ink.reduced) {
            jellyScaleX = 1.0; jellyScaleY = 1.0; jellyLagPx = 0.0
            return
        }
        var lag = (leadPos - tailPos) * 4.8
        var tensionBlend = 0.25 + 0.75 * smoothTanh((lag * tailVel) * 12.0)
        var signedAccel = leadAccel * smoothTanh(leadVel * 5.0)
        var lagStretch = clampVal(Math.abs(lag) * tensionBlend * 0.28, -0.075, 0.135)
        var velStretch = clampVal(Math.min(Math.abs(tailVel) * 4.0, 10.0) * 0.0075, 0.0, 0.055)
        var accelKick = clampVal(clampVal(signedAccel * 2.6, -50.0, 50.0) * 0.0013, -0.048, 0.048)
        var breathWobble = clampVal(breath * 0.68, -0.095, 0.10)
        var stretch = clampVal(lagStretch + velStretch + accelKick + breathWobble, -0.10, 0.20)
        jellyScaleX = 1.0 + stretch
        jellyScaleY = clampVal(1.0 / Math.pow(jellyScaleX, 0.56), 0.89, 1.07)
        jellyLagPx = clampVal(-lag * 4.2, -6.0, 6.0)
    }

    onVisualPositionChanged: {
        leadPos = visualPosition
        ensureTicking()
        if (lensVal > 0.01) trackSrc.scheduleUpdate()
    }

    onPressedChanged: {
        if (pressed) {
            prevLeadPos = visualPosition
            breathVel -= 0.72
            ensureTicking()
            trackSrc.scheduleUpdate()
            slLensAnim.stop()
            slLensAnim.to = 1.0
            slLensAnim.duration = ink.reduced ? 0 : 230
            slLensAnim.start()
        } else {
            breathVel -= 0.95
            ensureTicking()
            slLensAnim.stop()
            slLensAnim.to = 0.0
            slLensAnim.duration = ink.reduced ? 0 : 360
            slLensAnim.start()
        }
    }

    NumberAnimation {
        id: slLensAnim
        target: sl
        property: "lensVal"
        easing.type: Easing.OutCubic
    }

    FrameAnimation {
        id: slPhysics
        running: false
        onTriggered: {
            var now = Date.now()
            var dt = sl._lastTickMs > 0 ? sl.clampVal((now - sl._lastTickMs) / 1000.0, 0.002, 0.033) : 0.016
            sl._lastTickMs = now
            var h = dt * 0.25
            for (var s = 0; s < 4; s++) {
                var fT = (sl.leadPos - sl.tailPos) * 165.0 - sl.tailVel * 12.2
                sl.tailVel += fT * h
                sl.tailPos += sl.tailVel * h
                var fB = -sl.breath * 115.0 - sl.breathVel * 7.6
                sl.breathVel += fB * h
                sl.breath += sl.breathVel * h
            }
            var iv = (sl.leadPos - sl.prevLeadPos) / dt
            var ov = sl.leadVel
            sl.leadVel = sl.leadVel * 0.72 + iv * 0.28
            sl.leadAccel = sl.leadAccel * 0.78 + ((sl.leadVel - ov) / dt) * 0.22
            sl.prevLeadPos = sl.leadPos
            sl.updateGeom()

            var settled = !sl.pressed &&
                Math.abs(sl.leadPos - sl.tailPos) < 0.0005 &&
                Math.abs(sl.tailVel) < 0.003 &&
                Math.abs(sl.breath) < 0.0008 &&
                Math.abs(sl.breathVel) < 0.004 &&
                Math.abs(sl.leadVel) < 0.01
            if (settled) {
                sl.tailPos = sl.leadPos; sl.tailVel = 0; sl.breath = 0; sl.breathVel = 0
                sl.leadVel = 0; sl.leadAccel = 0; sl.updateGeom()
                slPhysics.stop()
            }
        }
    }

    background: Item {
        id: trackWrap
        x: sl.leftPadding
        y: 0
        width: sl.availableWidth
        height: sl.height

        Item {
            id: trackVisual
            anchors.fill: parent

            Rectangle {
                id: trackBar
                anchors.verticalCenter: parent.verticalCenter
                width: parent.width
                height: sl.pressed ? 6.5 : 5.0
                radius: height / 2
                color: ink.dark ? "#383840" : "#d9dce6"
                Behavior on height { NumberAnimation { duration: ink.duration(160); easing.type: Easing.OutCubic } }

                Rectangle {
                    width: sl.visualPosition * parent.width
                    height: parent.height
                    radius: parent.radius
                    color: ink.accent
                }
            }
        }

        ShaderEffectSource {
            id: trackSrc
            sourceItem: trackVisual
            hideSource: false
            live: sl.pressed || sl.lensVal > 0.01
            smooth: true
            textureSize: Qt.size(
                Math.max(4, Math.ceil(trackVisual.width * Math.max(1.0, Screen.devicePixelRatio))),
                Math.max(4, Math.ceil(trackVisual.height * Math.max(1.0, Screen.devicePixelRatio)))
            )
        }
    }

    handle: Item {
        id: thumbRoot
        readonly property real rawT: sl.clampVal(sl.lensVal, 0.0, 1.0)
        readonly property real popT: ink.reduced ? rawT : sl.easeOutBack(rawT)
        readonly property real restAlpha: sl.clampVal(1.0 - rawT * 1.15, 0.0, 1.0)
        readonly property real baseW: 26.0 + 13.0 * popT
        readonly property real baseH: 18.0 + 11.0 * popT
        readonly property real dropW: baseW * sl.jellyScaleX
        readonly property real dropH: baseH * sl.jellyScaleY
        readonly property real baseCenterX: sl.leftPadding + sl.visualPosition * (sl.availableWidth - 26.0) + 13.0

        x: baseCenterX - width * 0.5 + sl.jellyLagPx
        y: (sl.height - height) * 0.5
        width: dropW
        height: dropH

        Item {
            anchors.centerIn: parent
            width: 26.0 * (1.0 + (sl.jellyScaleX - 1.0) * 0.62)
            height: 18.0 * (1.0 + (sl.jellyScaleY - 1.0) * 0.62)
            visible: thumbRoot.restAlpha > 0.01
            opacity: thumbRoot.restAlpha
            Rectangle {
                anchors.fill: parent
                anchors.topMargin: 1.5; anchors.bottomMargin: -1.5
                radius: height / 2
                color: "#38000000"
            }
            Rectangle {
                anchors.fill: parent
                radius: height / 2
                color: "#ffffff"
                border.width: sl.visualFocus ? 2 : 0.75
                border.color: sl.visualFocus ? ink.accent : "#28000000"
            }
        }

        Item {
            anchors.fill: parent
            visible: thumbRoot.rawT > 0.01
            ShaderEffect {
                anchors.fill: parent
                visible: sl.useShader
                property vector2d dropletSize: Qt.vector2d(width, height)
                property vector2d dropletInPill: Qt.vector2d(thumbRoot.x - sl.leftPadding, thumbRoot.y)
                property vector2d pillSize: Qt.vector2d(trackWrap.width, trackWrap.height)
                property vector4d pillBg: Qt.vector4d(0, 0, 0, 0)
                property real darkMode: ink.dark ? 1.0 : 0.0
                property real intensity: thumbRoot.rawT
                property real pillOpacity: 0.0
                property variant activeLabels: trackSrc
                fragmentShader: "droplet_lens.frag.qsb"
            }
            Rectangle {
                anchors.fill: parent
                visible: !sl.useShader
                radius: height / 2
                color: Qt.rgba(1, 1, 1, 0.28 * thumbRoot.rawT)
                border.width: 1
                border.color: Qt.rgba(1, 1, 1, 0.55 * thumbRoot.rawT)
            }
        }
    }
}
