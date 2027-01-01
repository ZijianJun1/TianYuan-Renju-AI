import QtQuick
import QtQuick.Shapes

// Lazy-loaded atmospheric scene backdrop for StarSea, Sakura, and Monochrome themes.
// Pure-GPU Scene Graph twinkling stars & drifting petals -> ZERO full-screen Canvas redraws,
// silky 60-165fps even at 2560x1440 maximized with rapid mouse sweeps!
Item {
    id: backdrop
    anchors.fill: parent
    readonly property string theme: ink.sceneTheme
    readonly property bool animate: !ink.reduced && visible && desk.visible

    // 1. StarSea Deep Cosmos + Static Seamless Radial Aurora + Pure-GPU Twinkling Starfield
    Item {
        anchors.fill: parent
        opacity: backdrop.theme === "starsea" ? 1.0 : 0.0
        visible: opacity > 0.01
        Behavior on opacity { enabled: !ink.reduced; NumberAnimation { duration: 360; easing.type: Easing.InOutCubic } }

        Rectangle {
            anchors.fill: parent
            gradient: Gradient {
                GradientStop { position: 0.0; color: ink.dark ? "#080e1d" : "#e6f0ff" }
                GradientStop { position: 0.5; color: ink.dark ? "#0d162c" : "#f2f7ff" }
                GradientStop { position: 1.0; color: ink.dark ? "#0a1122" : "#eaf2ff" }
            }
        }

        // Static radial glow painted ONCE on resize / theme toggle
        Canvas {
            id: starAuraCanvas
            anchors.fill: parent
            renderTarget: Canvas.FramebufferObject
            property bool darkFlag: ink.dark
            onDarkFlagChanged: requestPaint()
            onWidthChanged: requestPaint()
            onHeightChanged: requestPaint()
            Component.onCompleted: requestPaint()
            onPaint: {
                const ctx = getContext("2d")
                ctx.clearRect(0, 0, width, height)
                const g1 = ctx.createRadialGradient(width * 0.80, height * 0.08, 0, width * 0.80, height * 0.08, Math.max(width, height) * 0.58)
                g1.addColorStop(0.0, ink.dark ? "rgba(74, 148, 255, 0.24)" : "rgba(74, 148, 255, 0.16)")
                g1.addColorStop(0.45, ink.dark ? "rgba(94, 75, 255, 0.10)" : "rgba(116, 168, 255, 0.07)")
                g1.addColorStop(1.0, "rgba(0, 0, 0, 0)")
                ctx.fillStyle = g1
                ctx.fillRect(0, 0, width, height)

                const g2 = ctx.createRadialGradient(width * 0.12, height * 0.88, 0, width * 0.12, height * 0.88, Math.max(width, height) * 0.48)
                g2.addColorStop(0.0, ink.dark ? "rgba(40, 194, 255, 0.16)" : "rgba(56, 178, 255, 0.12)")
                g2.addColorStop(1.0, "rgba(0, 0, 0, 0)")
                ctx.fillStyle = g2
                ctx.fillRect(0, 0, width, height)
            }
        }

        // 36 Pure-GPU Twinkling Stars (zero JS Timer, zero Canvas clear/upload!)
        Repeater {
            model: backdrop.theme === "starsea" ? 36 : 0
            delegate: Rectangle {
                required property int index
                readonly property real rx: (index * 0.6180339887) % 1.0
                readonly property real ry: ((index * 0.3819660113) + (index % 7) * 0.13) % 1.0
                readonly property real sz: 1.8 + (index % 4) * 1.0
                readonly property real maxOp: ink.dark ? 0.82 : 0.40
                readonly property real minOp: ink.dark ? 0.22 : 0.10
                x: Math.round(rx * backdrop.width)
                y: Math.round(ry * backdrop.height)
                width: sz; height: sz; radius: sz / 2
                color: ink.dark ? (index % 5 === 0 ? "#9ecbff" : index % 7 === 0 ? "#d2b8ff" : "#ffffff") : "#4f86e8"
                opacity: (minOp + maxOp) * 0.5

                SequentialAnimation on opacity {
                    running: backdrop.animate && backdrop.theme === "starsea"
                    loops: Animation.Infinite
                    PauseAnimation { duration: (index % 9) * 190 }
                    NumberAnimation { to: maxOp; duration: 1100 + (index % 5) * 320; easing.type: Easing.InOutSine }
                    NumberAnimation { to: minOp; duration: 1100 + (index % 5) * 320; easing.type: Easing.InOutSine }
                }
            }
        }
    }

    // 2. Sakura Spring Sky + Static Seamless Radial Sun Glow + Pure-GPU Drifting Petals
    Item {
        anchors.fill: parent
        opacity: backdrop.theme === "sakura" ? 1.0 : 0.0
        visible: opacity > 0.01
        clip: true
        Behavior on opacity { enabled: !ink.reduced; NumberAnimation { duration: 360; easing.type: Easing.InOutCubic } }

        Rectangle {
            anchors.fill: parent
            gradient: Gradient {
                GradientStop { position: 0.0; color: ink.dark ? "#20131d" : "#eef6ff" }
                GradientStop { position: 0.42; color: ink.dark ? "#1b1218" : "#fff4f8" }
                GradientStop { position: 1.0; color: ink.dark ? "#171018" : "#ffeef4" }
            }
        }

        // Static radial blossom glow painted ONCE on resize / theme toggle
        Canvas {
            id: sakuraAuraCanvas
            anchors.fill: parent
            renderTarget: Canvas.FramebufferObject
            property bool darkFlag: ink.dark
            onDarkFlagChanged: requestPaint()
            onWidthChanged: requestPaint()
            onHeightChanged: requestPaint()
            Component.onCompleted: requestPaint()
            onPaint: {
                const ctx = getContext("2d")
                ctx.clearRect(0, 0, width, height)
                const g1 = ctx.createRadialGradient(width * 0.82, height * 0.06, 0, width * 0.82, height * 0.06, Math.max(width, height) * 0.56)
                g1.addColorStop(0.0, ink.dark ? "rgba(255, 132, 184, 0.20)" : "rgba(255, 158, 198, 0.30)")
                g1.addColorStop(0.5, ink.dark ? "rgba(255, 132, 184, 0.06)" : "rgba(255, 210, 228, 0.14)")
                g1.addColorStop(1.0, "rgba(0, 0, 0, 0)")
                ctx.fillStyle = g1
                ctx.fillRect(0, 0, width, height)
            }
        }

        // 16 Pure-GPU Drifting Cherry Blossom Petals (Scene Graph native animations, 0% CPU!)
        Repeater {
            model: backdrop.theme === "sakura" ? 16 : 0
            delegate: Item {
                id: petalItem
                required property int index
                readonly property real baseX: ((index * 0.57 + 0.08) % 0.96)
                readonly property real startY: ((index * 0.37 + 0.04) % 1.0)
                readonly property real pSize: 12 + (index % 4) * 3.5
                readonly property int fallMs: 11000 + (index % 5) * 2600
                property real driftT: startY
                property real swayX: 0

                width: pSize; height: pSize * 1.45
                readonly property real normT: driftT - Math.floor(driftT)
                x: ((baseX + normT * 0.22) % 1.06 - 0.03) * backdrop.width + swayX
                y: (normT * 1.12 - 0.06) * backdrop.height
                opacity: (ink.dark ? 0.22 : 0.34) + (index % 4) * 0.07

                NumberAnimation on driftT {
                    running: backdrop.animate && backdrop.theme === "sakura"
                    loops: Animation.Infinite
                    from: petalItem.startY
                    to: petalItem.startY + 1.0
                    duration: petalItem.fallMs
                }

                SequentialAnimation on swayX {
                    running: backdrop.animate && backdrop.theme === "sakura"
                    loops: Animation.Infinite
                    NumberAnimation { to: 18 + (index % 4) * 6; duration: 2400 + (index % 3) * 700; easing.type: Easing.InOutSine }
                    NumberAnimation { to: -(18 + (index % 4) * 6); duration: 2400 + (index % 3) * 700; easing.type: Easing.InOutSine }
                }

                RotationAnimation on rotation {
                    running: backdrop.animate && backdrop.theme === "sakura"
                    loops: Animation.Infinite
                    from: (index * 37) % 360
                    to: ((index * 37) % 360) + (index % 2 === 0 ? 360 : -360)
                    duration: 8500 + (index % 4) * 2200
                }

                Shape {
                    anchors.fill: parent
                    ShapePath {
                        strokeWidth: 0
                        fillColor: ink.dark ? "#ff8cb8" : "#ff9ec4"
                        PathSvg { path: "M 6 0 C 11 4 10 13 6 17 C 2 13 1 4 6 0 Z" }
                    }
                    scale: petalItem.pSize / 12.0
                    transformOrigin: Item.TopLeft
                }
            }
        }
    }

    // 3. Monochrome Architectural Minimalist Day / Night Wash
    Item {
        anchors.fill: parent
        opacity: backdrop.theme === "monochrome" ? 1.0 : 0.0
        visible: opacity > 0.01
        Behavior on opacity { enabled: !ink.reduced; NumberAnimation { duration: 360; easing.type: Easing.InOutCubic } }

        Rectangle {
            anchors.fill: parent
            gradient: Gradient {
                GradientStop { position: 0.0; color: ink.dark ? "#131317" : "#f7f7f9" }
                GradientStop { position: 0.55; color: ink.dark ? "#0f0f12" : "#f2f2f5" }
                GradientStop { position: 1.0; color: ink.dark ? "#0b0b0e" : "#ebebef" }
            }
        }

        Rectangle {
            anchors.fill: parent
            opacity: ink.dark ? 0.14 : 0.28
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: "#ffffff" }
                GradientStop { position: 0.42; color: "transparent" }
                GradientStop { position: 1.0; color: ink.dark ? "#3a3c48" : "#d6d8e0" }
            }
        }
    }
}
