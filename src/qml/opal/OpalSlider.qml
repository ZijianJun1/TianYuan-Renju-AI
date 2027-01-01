import QtQuick
import QtQuick.Controls
import QtQuick.Window

// Apple HIG Optical Liquid Glass Continuous Slider (Two-Mass Jelly + Real GPU `droplet_lens.frag.qsb`!)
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
    function easeOutBack(t) { var s = 1.70158; var u = t - 1.0; return 1.0 + u * u * ((s + 1.0) * u + s) }

    function updateGeom() {
        if (ink.reduced) {
            jellyScaleX = 1.0; jellyScaleY = 1.0; jellyLagPx = 0.0
            return
        }
        var lag = (leadPos - tailPos) * 4.5
        var lagStretch = clampVal(Math.abs(lag) * 0.24, 0.0, 0.13)
        var velStretch = clampVal(Math.min(Math.abs(tailVel) * 3.5, 10.0) * 0.006, 0.0, 0.05)
        var accelKick = clampVal(Math.min(Math.abs(leadAccel) * 2.0, 40.0) * 0.0007, 0.0, 0.025)
        var breathWobble = clampVal(breath * 0.52, -0.07, 0.08)
        var stretch = clampVal(lagStretch + velStretch + accelKick + breathWobble, -0.07, 0.17)
        jellyScaleX = 1.0 + stretch
        jellyScaleY = clampVal(1.0 / Math.pow(jellyScaleX, 0.54), 0.90, 1.05)
        jellyLagPx = clampVal(-lag * 3.5, -5.0, 5.0)
    }

    onVisualPositionChanged: {
        leadPos = visualPosition
        if (!slPhysics.running) slPhysics.start()
        if (lensVal > 0.01) trackSrc.scheduleUpdate()
    }

    onPressedChanged: {
        if (pressed) {
            prevLeadPos = visualPosition
            breathVel -= 0.72
            if (!slPhysics.running) slPhysics.start()
            trackSrc.scheduleUpdate()
            slLensAnim.stop()
            slLensAnim.to = 1.0
            slLensAnim.duration = ink.reduced ? 0 : 200
            slLensAnim.start()
        } else {
            breathVel -= 0.90
            if (!slPhysics.running) slPhysics.start()
            slLensAnim.stop()
            slLensAnim.to = 0.0
            slLensAnim.duration = ink.reduced ? 0 : 340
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
            var dt = sl.clampVal(frameTime, 0.002, 0.033)
            var h = dt * 0.25
            for (var s = 0; s < 4; s++) {
                var fT = (sl.leadPos - sl.tailPos) * 210.0 - sl.tailVel * 24.6
                sl.tailVel += fT * h
                sl.tailPos += sl.tailVel * h
                var fB = -sl.breath * 150.0 - sl.breathVel * 18.6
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
                Math.abs(sl.breathVel) < 0.004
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

        // Resting crisp white pill (fades seamlessly into pure optical glass droplet on press!)
        Item {
            anchors.centerIn: parent
            width: 26.0 * (1.0 + (sl.jellyScaleX - 1.0) * 0.65)
            height: 18.0 * (1.0 + (sl.jellyScaleY - 1.0) * 0.65)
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
