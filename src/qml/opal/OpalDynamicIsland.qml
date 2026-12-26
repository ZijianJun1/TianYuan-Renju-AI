import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Pure-GPU In-App Apple Dynamic Island (AI Deep Search / GPU Warmup / Radar / AI Cricket)
Item {
    id: island
    objectName: "opalDynamicIsland"

    readonly property bool thinkingMode: !!(app.boardState && app.boardState.aiThinking)
    readonly property bool warmingMode: !thinkingMode && !!(app.gpuState && app.gpuState.warming)
    readonly property bool analysisMode: !thinkingMode && !warmingMode && !!(app.analysisState && app.analysisState.running)
    readonly property bool cricketMode: !thinkingMode && !warmingMode && !analysisMode && !!(app.cricketState && app.cricketState.running)

    readonly property real slotCap: (parent && parent.parent) ? Math.max(0, parent.parent.width - 12) : 360
    readonly property bool hasActivity: slotCap >= 196 && (thinkingMode || warmingMode || analysisMode || cricketMode)
    // Preserve last active mode during 160ms fade-out so the pill NEVER flashes as a hollow empty border!
    property string shownMode: "think"
    onThinkingModeChanged: if (thinkingMode) shownMode = "think"
    onWarmingModeChanged: if (warmingMode) shownMode = "warm"
    onAnalysisModeChanged: if (analysisMode) shownMode = "analysis"
    onCricketModeChanged: if (cricketMode) shownMode = "cricket"
    Component.onCompleted: {
        if (thinkingMode) shownMode = "think"
        else if (warmingMode) shownMode = "warm"
        else if (analysisMode) shownMode = "analysis"
        else if (cricketMode) shownMode = "cricket"
    }

    property bool _clickExpanded: false
    readonly property bool expanded: hasActivity && _clickExpanded
    readonly property bool peeking: hasActivity && !expanded && islandHover.hovered

    // Fixed constant width per state clamped cleanly inside the topbar center slot!
    readonly property real targetW: !hasActivity ? 180
                                  : shownMode === "think" ? (peeking ? 346 : 332)
                                  : shownMode === "warm" ? 304
                                  : shownMode === "analysis" ? 280
                                  : (expanded ? 336 : peeking ? 290 : 276)
    readonly property real targetH: !hasActivity ? 34 : (expanded ? 40 : peeking ? 37 : 35)
    readonly property var smoothCurve: [0.19, 1.0, 0.22, 1.0, 1.0, 1.0]

    width: Math.min(Math.max(180, slotCap), Math.max(180, targetW))
    height: targetH
    visible: opacity > 0.02
    opacity: hasActivity ? 1.0 : 0.0
    scale: hasActivity ? 1.0 : 0.95

    onHasActivityChanged: if (!hasActivity) _clickExpanded = false

    Behavior on width { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(island.expanded ? 240 : 180); easing.type: Easing.BezierSpline; easing.bezierCurve: island.smoothCurve } }
    Behavior on height { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(island.expanded ? 240 : 180); easing.type: Easing.BezierSpline; easing.bezierCurve: island.smoothCurve } }
    Behavior on opacity { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(160); easing.type: Easing.OutCubic } }
    Behavior on scale { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(180); easing.type: Easing.OutCubic } }

    Timer {
        id: leaveDelay
        interval: 340
        repeat: false
        onTriggered: if (!islandHover.hovered) island._clickExpanded = false
    }

    HoverHandler {
        id: islandHover
        onHoveredChanged: {
            if (hovered) leaveDelay.stop()
            else if (island._clickExpanded) leaveDelay.restart()
        }
    }

    Rectangle {
        anchors.fill: parent
        anchors.topMargin: 2; anchors.bottomMargin: -3; anchors.leftMargin: 1; anchors.rightMargin: 1
        radius: height / 2
        color: ink.dark ? "#4c000000" : "#160b162c"
    }

    Rectangle {
        id: pillSurface
        anchors.fill: parent
        radius: height / 2
        clip: true
        color: ink.dark ? "#f01d1f29" : "#f8ffffff"
        border.width: 1
        border.color: island.shownMode === "think" ? Qt.alpha(ink.accent, 0.52)
                    : island.shownMode === "warm" ? Qt.alpha(ink.good, 0.45)
                    : island.shownMode === "analysis" ? Qt.alpha(ink.accent, 0.45)
                    : Qt.alpha(ink.warn, 0.48)
        Behavior on border.color { ColorAnimation { duration: 160 } }

        Rectangle {
            anchors { left: parent.left; right: parent.right; top: parent.top; leftMargin: 18; rightMargin: 18; topMargin: 1 }
            height: 1
            color: ink.dark ? "#2affffff" : "#d8ffffff"
        }

        Rectangle {
            visible: island.shownMode === "analysis"
            anchors { left: parent.left; right: parent.right; bottom: parent.bottom; leftMargin: 18; rightMargin: 18; bottomMargin: 2 }
            height: 2.5; radius: 1.5; color: ink.wash
            Rectangle {
                readonly property real pct: Math.max(0.06, Math.min(1.0, Number((app.analysisState && app.analysisState.progress) || 0.12)))
                width: parent.width * pct
                height: parent.height; radius: 1.5
                color: ink.accent
                Behavior on width { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }
            }
        }

        // 1. Live AI Deep Search Mode
        RowLayout {
            visible: island.shownMode === "think"
            anchors { fill: parent; leftMargin: 13; rightMargin: 12 }
            spacing: 8
            Rectangle {
                width: 8; height: 8; radius: 4; color: ink.accent
                SequentialAnimation on opacity {
                    running: island.thinkingMode && !ink.reduced; loops: Animation.Infinite
                    NumberAnimation { from: 1.0; to: 0.28; duration: 520; easing.type: Easing.InOutSine }
                    NumberAnimation { from: 0.28; to: 1.0; duration: 520; easing.type: Easing.InOutSine }
                }
            }
            OpalText {
                id: thinkIslandText
                Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight
                size: 12; mono: true; font.weight: Font.DemiBold
                text: app.aiLiveText || ((app.gpuState.engineLabel || "AlphaRenju 6.5 GPU") + " 深度推演中…")
            }
        }

        // 2. Non-blocking Background RTX GPU Warmup Pulse
        RowLayout {
            visible: island.shownMode === "warm"
            anchors { fill: parent; leftMargin: 13; rightMargin: 13 }
            spacing: 8
            Rectangle {
                width: 8; height: 8; radius: 4; color: ink.good
                SequentialAnimation on opacity {
                    running: island.warmingMode && !ink.reduced; loops: Animation.Infinite
                    NumberAnimation { from: 1.0; to: 0.25; duration: 480; easing.type: Easing.InOutSine }
                    NumberAnimation { from: 0.25; to: 1.0; duration: 480; easing.type: Easing.InOutSine }
                }
            }
            OpalText {
                Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight
                size: 12; font.weight: Font.DemiBold
                text: "⚡ 正在后台唤醒 RTX 显卡 · AlphaRenju 6.5 GPU…"
            }
        }

        // 3. Full-Game Radar Analysis Mode
        RowLayout {
            visible: island.shownMode === "analysis"
            anchors { fill: parent; leftMargin: 12; rightMargin: 10 }
            spacing: 8
            RenjuIcon { name: "radar"; size: 14; tone: ink.accent }
            OpalText {
                Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight
                size: 12; font.weight: Font.DemiBold
                text: "全盘复盘雷达分析 · " + Math.round(((app.analysisState && app.analysisState.progress) || 0) * 100) + "%"
            }
        }

        // 4. AI Cricket Match Live Mode
        RowLayout {
            visible: island.shownMode === "cricket"
            anchors { fill: parent; leftMargin: 12; rightMargin: 8 }
            spacing: 8
            Rectangle {
                width: 8; height: 8; radius: 4; color: ink.warn
                SequentialAnimation on opacity {
                    running: island.cricketMode && !ink.reduced; loops: Animation.Infinite
                    NumberAnimation { from: 1.0; to: 0.3; duration: 500 }
                    NumberAnimation { from: 0.3; to: 1.0; duration: 500 }
                }
            }
            OpalText {
                Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight
                size: 12; mono: true; font.weight: Font.DemiBold
                text: "AI 斗蛐蛐 · 黑 " + ((app.cricketState && app.cricketState.stats && app.cricketState.stats.black) || 0)
                      + " · 和 " + ((app.cricketState && app.cricketState.stats && app.cricketState.stats.draw) || 0)
                      + " · 白 " + ((app.cricketState && app.cricketState.stats && app.cricketState.stats.white) || 0)
            }
            OpalButton {
                text: "暂停"; quiet: true; size: 11; implicitHeight: 24; curve: 12; tone: ink.warn
                onClicked: app.toggleCricket()
            }
        }

        MouseArea {
            anchors.fill: parent
            z: -1
            onClicked: {
                if (island.thinkingMode || island.cricketMode || island.analysisMode) desk.nav(0)
                else island._clickExpanded = !island._clickExpanded
            }
        }
    }
}
