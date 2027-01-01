import QtQuick
import QtQuick.Controls
import QtQuick.Window

// Apple HIG Optical Liquid Glass Continuous Slider (Two-Mass Jelly + Signed Acceleration Inertia + GPU `droplet_lens.frag.qsb`)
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

    // Two-Mass Liquid Jelly physics chasing visualPosition
    property real leadPos: visualPosition
    property real tailPos: visualPosition
    property real tailVel: 0.0
    property real prevLeadPos: visualPosition
    property real leadVel: 0.0
    property real leadAccel: 0.0
    property real breath: 0.0
    property real breathVel: 0.0
    property real jellyScaleX: 1.0
    property real jellyScaleY: 1.0
    property real jellyLagPx: 0.0

    function clampVal(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v) }
    function smoothTanh(x) { if (x > 6.0) return 1.0; if (x < -6.0) return -1.0; var e = Math.exp(2.0 * x); return (e - 1.0) / (e + 1.0) }
    function easeOutBack(t) { var s = 1.65; var u = t - 1.0; return 1.0 + u * u * ((s + 1.0) * u + s) }

    function updateGeom() {
        if (ink.reduced) {
            jellyScaleX = 1.0; jellyScaleY = 1.0; jellyLagPx = 0.0
            return
        }
        var lag = (leadPos - tailPos) * 5.2
        var tensionBlend = 0.22 + 0.78 * smoothTanh((lag * tailVel) * 14.0)
        var signedAccel = leadAccel * smoothTanh(leadVel * 5.0)

        var lagStretch = clampVal(Math.abs(lag) * tensionBlend * 0.30, -0.085, 0.145)
        var velStretch = clampVal(Math.min(Math.abs(tailVel) * 4.2, 10.0) * 0.0085, 0.0, 0.065)
        var accelKick = clampVal(clampVal(signedAccel * 2.8, -55.0, 55.0) * 0.0014, -0.055, 0.055)
        var breathWobble = clampVal(breath * 0.72, -0.105, 0.11)
        var stretch = clampVal(lagStretch + velStretch + accelKick + breathWobble, -0.11, 0.22)
        jellyScaleX = 1.0 + stretch
        jellyScaleY = clampVal(1.0 / Math.pow(jellyScaleX, 0.58), 0.87, 1.08)
        jellyLagPx = clampVal(-lag * 4.2, -6.5, 6.5)
    }

    onVisualPositionChanged: {
        leadPos = visualPosition
        if (!slPhysics.running) slPhysics.start()
        if (lensVal > 0.01) trackSrc.scheduleUpdate()
    }

    onPressedChanged: {
        if (pressed) {
            slSettleTimer.stop()
            prevLeadPos = visualPosition
            breathVel -= 0.85
            if (!slPhysics.running) slPhysics.start()
            trackSrc.scheduleUpdate()
            slLensAnim.stop()
            slLensAnim.to = 1.0
            slLensAnim.duration = ink.reduced ? 0 : 200
            slLensAnim.start()
        } else {
            breathVel -= 1.15
            if (!slPhysics.running) slPhysics.start()
            slSettleTimer.restart()
        }
    }

    Timer {
        id: slSettleTimer
        interval: 90
        repeat: false
        onTriggered: {
            if (!sl.pressed) {
                slLensAnim.stop()
                slLensAnim.to = 0.0
                slLensAnim.duration = ink.reduced ? 0 : 380
                slLensAnim.start()
            }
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
            var dt = sl.clampVal(frameTime, 0.002, 0.033)
            var h = dt * 0.25
            for (var s = 0; s < 4; s++) {
                // Lush two-mass liquid jelly (tailPos zeta=0.45, breath zeta=0.34 -> ~520ms organic settle!)
                var fT = (sl.leadPos - sl.tailPos) * 135.0 - sl.tailVel * 10.6
                sl.tailVel += fT * h
                sl.tailPos += sl.tailVel * h
                var fB = -sl.breath * 108.0 - sl.breathVel * 7.0
                sl.breathVel += fB * h
                sl.breath += sl.breathVel * h
            }
            var iv = (sl.leadPos - sl.prevLeadPos) / dt
            var ov = sl.leadVel
            sl.leadVel = sl.leadVel * 0.60 + iv * 0.40
            sl.leadAccel = sl.leadAccel * 0.68 + sl.clampVal((sl.leadVel - ov) / dt, -30.0, 30.0) * 0.32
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

        // Resting crisp white pill (inherits lush jelly rebound seamlessly through dissolve!)
        Item {
            anchors.centerIn: parent
            width: 26.0 * (1.0 + (sl.jellyScaleX - 1.0) * 0.78)
            height: 18.0 * (1.0 + (sl.jellyScaleY - 1.0) * 0.78)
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

        // Elevated weightless optical Liquid Glass droplet refracting the colored track bar beneath!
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
