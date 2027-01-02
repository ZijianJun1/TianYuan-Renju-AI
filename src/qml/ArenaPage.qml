import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "opal"

Item {
    id: arenaPage
    readonly property var info: app.arenaInfo
    readonly property var clk: app.clockState
    readonly property var tel: app.telemetry
    readonly property var crk: app.cricketState
    readonly property var an: app.analysisState
    readonly property bool inspectorRequested: !!app.options.inspectorOpen && !app.options.focusMode
    readonly property bool dockedInspector: inspectorRequested && width >= 840
    readonly property bool drawerInspector: inspectorRequested && width < 840
    readonly property int resolvedInspectorWidth: dockedInspector
        ? Math.min(app.options.inspectorWidth, Math.max(300, Math.round(width * 0.36)))
        : Math.min(356, Math.max(280, Math.round(width - 28)))
    property int inspectorTab: 0

    RowLayout {
        id: arenaRow
        anchors.fill: parent
        anchors.margins: app.options.focusMode ? 10 : 12
        anchors.topMargin: 4
        spacing: 14

        // ==================== CENTER STAGE: BOARD & HUD ====================
        ColumnLayout {
            id: arenaStage
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumWidth: 0
            spacing: 8

            // Players & Clocks Capsule Row
            RowLayout {
                Layout.fillWidth: true
                Layout.maximumWidth: Math.min(arenaStage.width, Math.max(460, boardContainer.boardSide))
                Layout.alignment: Qt.AlignHCenter
                spacing: 10

                // Black Player Card
                OpalCard {
                    Layout.fillWidth: true
                    Layout.preferredWidth: 1
                    Layout.minimumWidth: 0
                    implicitHeight: 54
                    border.width: (!info.gameOver && info.activeTurn === 1) ? 1.8 : 1
                    border.color: (!info.gameOver && info.activeTurn === 1) ? ink.accent : ink.hair
                    RowLayout {
                        anchors { fill: parent; leftMargin: 11; rightMargin: 11 }
                        spacing: 9
                        Rectangle {
                            width: 28; height: 28; radius: 14
                            gradient: Gradient {
                                GradientStop { position: 0.0; color: "#5c6473" }
                                GradientStop { position: 0.45; color: "#1d2129" }
                                GradientStop { position: 1.0; color: "#08090c" }
                            }
                            border.width: 1; border.color: "#44ffffff"
                            OpalText { anchors.centerIn: parent; text: "黑"; size: 11; font.weight: Font.Bold; color: "#fbbf24" }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 1
                            OpalText { text: info.blackName; size: 13; font.weight: Font.DemiBold; Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight }
                            OpalText { text: info.blackSub; size: 10.5; color: ink.secondary; Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight }
                        }
                        Rectangle {
                            Layout.preferredHeight: 28
                            Layout.preferredWidth: Math.max(54, Math.ceil(blkClk.implicitWidth) + 16)
                            radius: 8; clip: true
                            color: clk.blackLow ? Qt.alpha(ink.bad, 0.18) : ink.wash
                            border.width: 1; border.color: clk.blackLow ? ink.bad : ink.hair
                            OpalText {
                                id: blkClk; anchors.centerIn: parent; text: clk.black
                                mono: true; size: 13; font.weight: Font.DemiBold
                                color: clk.blackLow ? ink.bad : ink.title
                            }
                        }
                    }
                }

                // White Player Card
                OpalCard {
                    Layout.fillWidth: true
                    Layout.preferredWidth: 1
                    Layout.minimumWidth: 0
                    implicitHeight: 54
                    border.width: (!info.gameOver && info.activeTurn === 2) ? 1.8 : 1
                    border.color: (!info.gameOver && info.activeTurn === 2) ? ink.accent : ink.hair
                    RowLayout {
                        anchors { fill: parent; leftMargin: 11; rightMargin: 11 }
                        spacing: 9
                        Rectangle {
                            width: 28; height: 28; radius: 14
                            gradient: Gradient {
                                GradientStop { position: 0.0; color: "#ffffff" }
                                GradientStop { position: 0.65; color: "#e5e5ea" }
                                GradientStop { position: 1.0; color: "#b6b8c2" }
                            }
                            border.width: 1; border.color: "#30000000"
                            OpalText { anchors.centerIn: parent; text: "白"; size: 11; font.weight: Font.Bold; color: "#1d1d1f" }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 1
                            OpalText { text: info.whiteName; size: 13; font.weight: Font.DemiBold; Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight }
                            OpalText { text: info.whiteSub; size: 10.5; color: ink.secondary; Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight }
                        }
                        Rectangle {
                            Layout.preferredHeight: 28
                            Layout.preferredWidth: Math.max(54, Math.ceil(whtClk.implicitWidth) + 16)
                            radius: 8; clip: true
                            color: clk.whiteLow ? Qt.alpha(ink.bad, 0.18) : ink.wash
                            border.width: 1; border.color: clk.whiteLow ? ink.bad : ink.hair
                            OpalText {
                                id: whtClk; anchors.centerIn: parent; text: clk.white
                                mono: true; size: 13; font.weight: Font.DemiBold
                                color: clk.whiteLow ? ink.bad : ink.title
                            }
                        }
                    }
                }
            }

            // Winrate & Status Silk Strip
            OpalCard {
                Layout.fillWidth: true
                Layout.maximumWidth: Math.min(arenaStage.width, Math.max(460, boardContainer.boardSide))
                Layout.alignment: Qt.AlignHCenter
                implicitHeight: 46
                curve: 12
                ColumnLayout {
                    anchors { fill: parent; leftMargin: 12; rightMargin: 12; topMargin: 7; bottomMargin: 7 }
                    spacing: 5
                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Rectangle {
                            Layout.preferredHeight: 22
                            Layout.preferredWidth: Math.min(204, Math.ceil(opTxt.implicitWidth) + 20)
                            radius: 6; clip: true
                            color: ink.selected
                            OpalText {
                                id: opTxt; anchors.centerIn: parent
                                text: info.openingLabel; size: 11; color: ink.link; font.weight: Font.DemiBold
                            }
                        }
                        OpalText { Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight; text: info.turnText; size: 12; font.weight: Font.Medium }
                        OpalText {
                            text: "黑 " + (info.wdlBlack !== undefined ? info.wdlBlack.toFixed(0) : info.blackWinProb.toFixed(0)) + "% · 和 " + (info.wdlDraw !== undefined ? info.wdlDraw.toFixed(0) : "4") + "% · 白 " + (info.wdlWhite !== undefined ? info.wdlWhite.toFixed(0) : (100 - info.blackWinProb).toFixed(0)) + "% · 第 " + info.viewStep + " 手"
                            mono: true; size: 11; color: ink.secondary
                        }
                    }
                    // Smooth WDL 3-Segment Track (Black Win / Draw / White Win)
                    Rectangle {
                        Layout.fillWidth: true; height: 7; radius: 3.5
                        color: ink.dark ? "#e2e6ef" : "#eef1f7"
                        clip: true
                        readonly property real wB: (info.wdlBlack !== undefined ? info.wdlBlack : info.blackWinProb) / 100.0
                        readonly property real wD: (info.wdlDraw !== undefined ? info.wdlDraw : 4.0) / 100.0
                        Rectangle {
                            id: wdlBlackBar
                            anchors { left: parent.left; top: parent.top; bottom: parent.bottom }
                            width: Math.max(3, parent.width * parent.wB)
                            gradient: Gradient {
                                orientation: Gradient.Horizontal
                                GradientStop { position: 0.0; color: "#151821" }
                                GradientStop { position: 0.72; color: "#2d3345" }
                                GradientStop { position: 1.0; color: ink.accent }
                            }
                            Behavior on width {
                                enabled: !ink.reduced
                                NumberAnimation { duration: 240; easing.type: Easing.OutCubic }
                            }
                        }
                        Rectangle {
                            anchors { left: wdlBlackBar.right; top: parent.top; bottom: parent.bottom }
                            width: Math.max(0, parent.width * parent.wD)
                            color: ink.dark ? "#7d8597" : "#9aa3b2"
                            Behavior on width {
                                enabled: !ink.reduced
                                NumberAnimation { duration: 240; easing.type: Easing.OutCubic }
                            }
                        }
                    }
                }
            }

            // Tournament Protocol Banner (RIF Classic / Swap2)
            Rectangle {
                visible: !!(info.protocol && info.protocol.visible)
                Layout.fillWidth: true
                Layout.maximumWidth: Math.max(460, boardContainer.boardSide)
                Layout.alignment: Qt.AlignHCenter
                implicitHeight: protoRow.implicitHeight + 14
                radius: 12
                color: Qt.alpha(ink.accent, ink.dark ? 0.18 : 0.10)
                border.width: 1
                border.color: Qt.alpha(ink.accent, 0.45)
                RowLayout {
                    id: protoRow
                    anchors { fill: parent; margins: 7; leftMargin: 12; rightMargin: 10 }
                    spacing: 8
                    OpalText {
                        Layout.fillWidth: true; wrapMode: Text.Wrap; size: 12
                        font.weight: Font.Medium; text: info.protocol ? info.protocol.text : ""
                    }
                    Repeater {
                        model: info.protocol ? info.protocol.actions : []
                        delegate: OpalButton {
                            required property var modelData
                            text: modelData.label
                            primary: !!modelData.primary
                            size: 12; implicitHeight: 28
                            onClicked: app.handleProtocolAction(modelData.id)
                        }
                    }
                }
            }

            // Central Adaptive 1:1 Board Stage
            Item {
                id: boardContainer
                Layout.fillWidth: true
                Layout.fillHeight: true
                readonly property real boardSide: Math.max(300, Math.floor(Math.min(width, height)))

                RenjuBoard {
                    id: renjuBoard
                    objectName: "mainRenjuBoard"
                    width: boardContainer.boardSide
                    height: boardContainer.boardSide
                    anchors.centerIn: parent
                }
            }

            // Bottom Floating Action Capsule Toolbar
            OpalCard {
                id: actionBar
                readonly property bool compactBar: arenaStage.width < 660
                Layout.fillWidth: true
                Layout.maximumWidth: Math.min(arenaStage.width, Math.max(toolbarRow.implicitWidth + 16, boardContainer.boardSide))
                Layout.alignment: Qt.AlignHCenter
                implicitHeight: 46
                curve: 14
                RowLayout {
                    id: toolbarRow
                    anchors { fill: parent; leftMargin: 6; rightMargin: 6 }
                    spacing: actionBar.compactBar ? 2 : 3
                    OpalButton { glyph: "refresh"; iconSize: 15; text: "新局"; hint: "开始新对局 (Ctrl+N)"; primary: true; size: 12; implicitHeight: 31; onClicked: app.startNewGame("") }
                    OpalButton { glyph: "undo"; iconSize: 15; text: "悔棋"; hint: "悔棋 (Ctrl+Z)"; size: 12; implicitHeight: 31; onClicked: app.undoMove() }
                    OpalButton { glyph: "sparkles"; iconSize: 15; text: "支招"; size: 12; implicitHeight: 31; hint: "AI 支招 (H)"; onClicked: app.requestHint() }
                    OpalButton { glyph: "save"; iconSize: 15; text: actionBar.compactBar ? "" : "保存"; size: 12; implicitHeight: 31; hint: "保存当前棋局至棋谱库 (Ctrl+S)"; onClicked: app.saveCurrentGameToLibrary() }
                    OpalButton { glyph: "handshake"; iconSize: 15; text: actionBar.compactBar ? "" : "提和"; hint: "向对手提议和棋"; size: 12; implicitHeight: 31; visible: info.gameMode !== "aivai"; onClicked: app.proposeDraw() }
                    OpalButton { glyph: "flag"; iconSize: 15; text: actionBar.compactBar ? "" : "认输"; hint: "认输结束本局"; danger: true; size: 12; implicitHeight: 31; visible: info.gameMode !== "aivai"; onClicked: app.resignGame() }

                    Item { Layout.fillWidth: true; Layout.minimumWidth: 2 }

                    Rectangle { width: 1; height: 18; color: ink.hair; Layout.leftMargin: 1; Layout.rightMargin: 1 }

                    OpalButton {
                        text: "手数"; size: 11.5; implicitWidth: 42; implicitHeight: 29; quiet: true; active: !!app.options.showMoveNums
                        onClicked: app.setOption("showMoveNums", !app.options.showMoveNums)
                    }
                    OpalButton {
                        text: "禁手"; size: 11.5; implicitWidth: 42; implicitHeight: 29; quiet: true; active: !!app.options.showForbidden
                        onClicked: app.setOption("showForbidden", !app.options.showForbidden)
                    }
                    OpalButton {
                        text: "热力"; size: 11.5; implicitWidth: 42; implicitHeight: 29; quiet: true; active: !!app.options.showHeatmap
                        onClicked: app.setOption("showHeatmap", !app.options.showHeatmap)
                    }
                    OpalButton {
                        glyph: "focus"; iconSize: 15; quiet: true; implicitWidth: 30; implicitHeight: 29; active: !!app.options.focusMode
                        hint: app.options.focusMode ? "退出专注模式 (F)" : "禅意专注模式 (F)"
                        onClicked: app.toggleFocusMode()
                    }
                }
            }
        }

        // Docked Right Inspector Layout Reservation Slot
        Item {
            id: inspectorDockSlot
            visible: arenaPage.dockedInspector
            Layout.preferredWidth: arenaPage.resolvedInspectorWidth
            Layout.fillHeight: true
        }
    }

    // Floating Drawer Click-Outside Scrim (only when window is compact < 840px and Inspector is opened)
    Rectangle {
        visible: arenaPage.drawerInspector
        anchors.fill: parent
        z: 24
        color: Qt.alpha("#000000", ink.dark ? 0.38 : 0.16)
        MouseArea {
            anchors.fill: parent
            onClicked: app.setOption("inspectorOpen", false)
        }
    }

    // Floating Drawer Soft Drop Shadow (only in compact overlay drawer mode)
    Rectangle {
        visible: arenaPage.drawerInspector
        z: 24.5
        x: inspectorPane.x - 4
        y: inspectorPane.y + 4
        width: inspectorPane.width + 8
        height: inspectorPane.height + 6
        radius: 20
        color: ink.dark ? "#70000000" : "#1c0b162c"
    }

    // ==================== RIGHT INTELLIGENT INSPECTOR (DOCKED OR FLOATING DRAWER) ====================
    OpalCard {
        id: inspectorPane
        visible: arenaPage.dockedInspector || arenaPage.drawerInspector
        z: arenaPage.drawerInspector ? 25 : 2
        x: arenaPage.dockedInspector ? (arenaRow.x + inspectorDockSlot.x) : (arenaPage.width - width - 12)
        y: arenaPage.dockedInspector ? (arenaRow.y + inspectorDockSlot.y) : 4
        width: arenaPage.resolvedInspectorWidth
        height: arenaPage.dockedInspector ? inspectorDockSlot.height : Math.max(200, arenaPage.height - 16)
        curve: 16
        color: arenaPage.drawerInspector ? (ink.dark ? "#ff171a22" : "#fff8f9fc") : ink.base
        border.color: arenaPage.drawerInspector ? ink.border : ink.hair

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 12
            spacing: 10

            RowLayout {
                z: 10
                Layout.fillWidth: true
                spacing: 6
                OpalTabs {
                    Layout.fillWidth: true
                    labels: ["对局配置", "算路与复盘", "棋谱 (" + info.moveCount + ")"]
                    current: arenaPage.inspectorTab
                    onChosen: function(i) { arenaPage.inspectorTab = i }
                }
                OpalButton {
                    visible: arenaPage.drawerInspector
                    glyph: "close"
                    quiet: true
                    implicitWidth: 30
                    implicitHeight: 30
                    hint: "收起右侧面板"
                    onClicked: app.setOption("inspectorOpen", false)
                }
            }

                // -------- TAB 0: BATTLE & RULES CONFIG --------
                Flickable {
                    visible: arenaPage.inspectorTab === 0
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.leftMargin: -24
                    Layout.rightMargin: -24
                    clip: true
                    contentHeight: cfgCol.implicitHeight + 14
                    boundsBehavior: Flickable.DragAndOvershootBounds
                    ScrollBar.vertical: OpalScrollBar {}

                    ColumnLayout {
                        id: cfgCol
                        x: 24
                        y: 4
                        width: parent.width - 48
                        spacing: 12

                        ColumnLayout {
                            Layout.fillWidth: true; spacing: 6
                            OpalText { text: "对战模式"; size: 11.5; font.weight: Font.DemiBold; color: ink.secondary }
                            OpalTabs {
                                Layout.fillWidth: true
                                labels: ["玩家 vs AI", "双人轮流", "AI 斗蛐蛐"]
                                current: ({ pvai: 0, pvp: 1, aivai: 2 })[info.gameMode] || 0
                                onChosen: function(i) { app.setGameMode(["pvai", "pvp", "aivai"][i]) }
                            }
                        }

                        // PvAI Panel
                        ColumnLayout {
                            visible: info.gameMode === "pvai"
                            Layout.fillWidth: true; spacing: 10

                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 4
                                OpalText { text: "玩家执子"; size: 11.5; color: ink.secondary }
                                OpalTabs {
                                    Layout.fillWidth: true
                                    labels: info.renjuActive
                                            ? ["执黑先行 (有禁手)", "执白后行 (可抓禁)"]
                                            : ["执黑先行 (无禁手)", "执白后行 (无禁手)"]
                                    current: info.humanColor === 1 ? 0 : 1
                                    onChosen: function(i) { app.setHumanColor(i === 0 ? 1 : 2) }
                                }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 4
                                OpalText { text: "AI 引擎强度与算力"; size: 11.5; color: ink.secondary }
                                OpalChoice {
                                    Layout.fillWidth: true
                                    currentVal: info.aiLevel
                                    choices: app.aiProfilesList.map(p => ({ id: p.id, name: p.name, sub: p.subtitle, tag: p.tag, buttonText: p.buttonText }))
                                    onChosen: function(v) { app.setAiLevel(String(v)) }
                                }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 4
                                OpalText { text: "思考节奏 (动态钟控 · 时间充裕多深算)"; size: 11.5; color: ink.secondary }
                                OpalTabs {
                                    Layout.fillWidth: true
                                    labels: ["快捷", "标准", "深度长考"]
                                    current: ({ quick: 0, fast: 0, standard: 1, deep: 2 })[app.options.thinkPace] !== undefined
                                             ? ({ quick: 0, fast: 0, standard: 1, deep: 2 })[app.options.thinkPace] : 1
                                    onChosen: function(i) { app.setOption("thinkPace", ["quick", "standard", "deep"][i]) }
                                }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 4
                                OpalText { text: "AI 棋风偏好 (先手权 · df-pn 追杀主动度)"; size: 11.5; color: ink.secondary }
                                OpalTabs {
                                    Layout.fillWidth: true
                                    labels: ["锐利强攻", "均衡大师", "沉稳控盘"]
                                    current: ({ sharp: 0, balanced: 1, solid: 2 })[app.options.playStyle] !== undefined
                                             ? ({ sharp: 0, balanced: 1, solid: 2 })[app.options.playStyle] : 0
                                    onChosen: function(i) { app.setOption("playStyle", ["sharp", "balanced", "solid"][i]) }
                                }
                            }
                        }

                        // PvP Panel
                        OpalCard {
                            visible: info.gameMode === "pvp"
                            Layout.fillWidth: true; implicitHeight: pvpTxt.implicitHeight + 20; curve: 11
                            color: ink.wash
                            OpalText {
                                id: pvpTxt; anchors { fill: parent; margins: 10 }
                                wrapMode: Text.Wrap; size: 12; color: ink.secondary
                                text: "同屏双人轮流对弈：支持键盘方向键 + 回车落子、悔棋、协议提和、随时点击“支招”让 C++20 引擎审局，局后自动归档至棋谱库。"
                            }
                        }

                        // AI vs AI Cricket Panel
                        ColumnLayout {
                            visible: info.gameMode === "aivai"
                            Layout.fillWidth: true; spacing: 9

                            RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                ColumnLayout {
                                    Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0; spacing: 3
                                    OpalText { text: "执黑 AI"; size: 11.5; color: ink.warn; font.weight: Font.DemiBold }
                                    OpalChoice {
                                        Layout.fillWidth: true
                                        currentVal: crk.blackProfile
                                        choices: app.cricketProfilesList.map(p => ({ id: p.id, name: p.name, sub: p.subtitle, tag: p.tag, buttonText: p.name }))
                                        onChosen: function(v) { app.setCricketOption("blackProfile", v) }
                                    }
                                }
                                ColumnLayout {
                                    Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0; spacing: 3
                                    OpalText { text: "执白 AI"; size: 11.5; color: ink.accent; font.weight: Font.DemiBold }
                                    OpalChoice {
                                        Layout.fillWidth: true
                                        currentVal: crk.whiteProfile
                                        choices: app.cricketProfilesList.map(p => ({ id: p.id, name: p.name, sub: p.subtitle, tag: p.tag, buttonText: p.name }))
                                        onChosen: function(v) { app.setCricketOption("whiteProfile", v) }
                                    }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                OpalButton {
                                    Layout.fillWidth: true; primary: true
                                    glyph: crk.running ? "pause" : "play"
                                    text: crk.running ? "暂停斗蛐蛐" : "开始 AI 互搏"
                                    onClicked: app.toggleCricket()
                                }
                                OpalButton { glyph: "step"; text: "单步"; onClicked: app.stepCricketOnce() }
                                OpalButton { text: "清零"; onClicked: app.resetCricketStats() }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 4
                                OpalText { text: "AI 自主控时节奏 (不设 1.2s 封顶，遇险自动延考)"; size: 11.5; color: ink.secondary }
                                OpalTabs {
                                    Layout.fillWidth: true
                                    labels: ["快捷", "标准", "深度长考"]
                                    current: ({ quick: 0, fast: 0, standard: 1, deep: 2 })[app.options.thinkPace] !== undefined
                                             ? ({ quick: 0, fast: 0, standard: 1, deep: 2 })[app.options.thinkPace] : 1
                                    onChosen: function(i) { app.setOption("thinkPace", ["quick", "standard", "deep"][i]) }
                                }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 4
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    OpalText { text: "最快落子间隔"; size: 11.5; color: ink.secondary }
                                    OpalSlider {
                                        Layout.fillWidth: true; from: 0; to: 3000; stepSize: 50
                                        value: Math.min(3000, crk.speedMs)
                                        onMoved: app.setCricketOption("speedMs", Math.round(value))
                                    }
                                    Rectangle {
                                        width: 78; height: 28; radius: 8
                                        color: ink.wash
                                        border.width: 1; border.color: crkSpeedInput.activeFocus ? ink.accent : ink.hair
                                        RowLayout {
                                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 6; spacing: 2
                                            TextInput {
                                                id: crkSpeedInput
                                                Layout.fillWidth: true; Layout.fillHeight: true
                                                clip: true
                                                verticalAlignment: TextInput.AlignVCenter
                                                horizontalAlignment: TextInput.AlignRight
                                                color: ink.title; font.family: ink.monoFace; font.pixelSize: 12
                                                selectByMouse: true
                                                validator: IntValidator { bottom: 0; top: 60000 }
                                                text: String(crk.speedMs)
                                                onEditingFinished: {
                                                    const v = parseInt(text)
                                                    if (!isNaN(v)) app.setCricketOption("speedMs", Math.max(0, Math.min(60000, v)))
                                                    else text = String(crk.speedMs)
                                                }
                                                Keys.onReturnPressed: focus = false
                                            }
                                            OpalText { text: "ms"; mono: true; size: 10.5; color: ink.muted }
                                        }
                                    }
                                }
                                OpalText {
                                    Layout.fillWidth: true; wrapMode: Text.Wrap; size: 10.5; color: ink.muted
                                    text: "仅设防瞬落下限（可手动输入 0~60000ms）；思考耗时超下限时算完即落，绝不截断深算。"
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                OpalText { text: "连续 26 开局自动巡回赛"; size: 12; Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight }
                                OpalToggle { checked: !!crk.loop; onClicked: app.setCricketOption("loop", !crk.loop) }
                            }

                            // 3-tile cricket scoreboard
                            GridLayout {
                                Layout.fillWidth: true; columns: 3; columnSpacing: 8
                                Repeater {
                                    model: [
                                        { lbl: "黑胜", val: String(crk.stats.black), col: ink.warn },
                                        { lbl: "白胜", val: String(crk.stats.white), col: ink.accent },
                                        { lbl: "和棋", val: String(crk.stats.draw), col: ink.title }
                                    ]
                                    delegate: OpalCard {
                                        required property var modelData
                                        Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0
                                        implicitHeight: 48; curve: 10; color: ink.wash
                                        ColumnLayout {
                                            anchors.centerIn: parent; spacing: 1
                                            OpalText { text: modelData.lbl; size: 10.5; color: ink.secondary; Layout.alignment: Qt.AlignHCenter }
                                            OpalText { text: modelData.val; size: 14; mono: true; font.weight: Font.Bold; color: modelData.col; Layout.alignment: Qt.AlignHCenter }
                                        }
                                    }
                                }
                            }
                        }

                        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

                        // Rules & Clock Section (Fixed: Clock is ALWAYS configurable in PvAI & PvP!)
                        ColumnLayout {
                            Layout.fillWidth: true; spacing: 8
                            RowLayout {
                                Layout.fillWidth: true
                                OpalText { text: "国际大赛规则协议"; size: 11.5; font.weight: Font.DemiBold; color: ink.secondary; Layout.fillWidth: true }
                                Rectangle {
                                    Layout.preferredHeight: 20
                                    Layout.preferredWidth: Math.ceil(rTag.implicitWidth) + 14
                                    radius: 6; clip: true
                                    color: info.renjuActive ? Qt.alpha(ink.bad, 0.14) : Qt.alpha(ink.good, 0.14)
                                    OpalText {
                                        id: rTag; anchors.centerIn: parent; size: 10.5; font.weight: Font.DemiBold
                                        color: info.renjuActive ? ink.bad : ink.good
                                        text: info.renjuActive
                                              ? (info.centerFirstRequired ? "黑禁手 · 天元起手" : "黑禁手 · 任意起手")
                                              : "黑白无禁手"
                                    }
                                }
                            }
                            OpalChoice {
                                Layout.fillWidth: true
                                currentVal: info.rulePreset
                                choices: [
                                    { id: "rif_standard",    name: "RIF 国际连珠标准",   sub: "黑方三三/四四/长连禁手 · 强制首手天元 H8",   tag: "有禁手", buttonText: "RIF 国际连珠标准 (黑禁手 · 天元起手)" },
                                    { id: "renju_free_open", name: "有禁手 · 自由开局",  sub: "黑方三三/四四/长连禁手 · 不强制天元起手",     tag: "有禁手", buttonText: "有禁手自由开局 (黑禁手 · 任意起手)" },
                                    { id: "freestyle",       name: "自由无禁手五子棋",   sub: "黑白均无禁手 · 任意起手 · 五连即胜 (直接对弈)", tag: "无禁手", buttonText: "自由无禁手五子棋 (无禁手 · 五连即胜)" },
                                    { id: "rif_classic",     name: "RIF 世锦赛经典协议", sub: "假先方自摆前3手 · 三手交换 + 五手两打",       tag: "锦标赛", buttonText: "RIF 世锦赛经典 (假先摆3手 · 三手交换)" },
                                    { id: "swap2_gomoku",    name: "Swap2 锦标赛协议",   sub: "无禁手 · 假先方自摆前3手 · 二次交换选边",     tag: "锦标赛", buttonText: "Swap2 锦标赛 (无禁手 · 假先摆3手)" }
                                ]
                                onChosen: function(v) { app.setRulePreset(String(v)) }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                ColumnLayout {
                                    Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0; spacing: 3
                                    OpalText { text: "赛会时限 (通用)"; size: 11; color: ink.secondary }
                                    OpalChoice {
                                        Layout.fillWidth: true
                                        currentVal: app.options.clockMinutes
                                        choices: [
                                            { id: 0,  name: "不限时 (∞)" },
                                            { id: 5,  name: "5 分钟快棋" },
                                            { id: 10, name: "10 分钟包干" },
                                            { id: 15, name: "15 分钟赛制" },
                                            { id: 30, name: "30 分钟慢棋" }
                                        ]
                                        onChosen: function(v) { app.setOption("clockMinutes", Number(v)) }
                                    }
                                }
                                ColumnLayout {
                                    Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0; spacing: 3
                                    OpalText { text: "禁手裁决"; size: 11; color: ink.secondary }
                                    OpalChoice {
                                        Layout.fillWidth: true
                                        enabled: info.renjuActive
                                        currentVal: app.options.forbiddenEnforce
                                        choices: [
                                            { id: "block", name: "防误触拦截" },
                                            { id: "lose",  name: "严格抓禁判负" }
                                        ]
                                        onChosen: function(v) { app.setOption("forbiddenEnforce", String(v)) }
                                    }
                                }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 3
                                OpalText { text: "快速载入 RIF 26 指定开局"; size: 11; color: ink.secondary }
                                OpalChoice {
                                    Layout.fillWidth: true
                                    currentVal: ""
                                    choices: [{ id: "", name: "自由布子 / 按当前规则开局" }].concat(
                                        app.openingsCatalog.map(o => ({ id: o.code, name: o.code + " " + o.name + "局 (" + o.type + " · " + o.note + ")" }))
                                    )
                                    onChosen: function(v) { if (v) app.startNewGame(String(v)) }
                                }
                            }
                        }
                    }
                }

                // -------- TAB 1: AI TELEMETRY & POST-GAME RADAR --------
                Flickable {
                    visible: arenaPage.inspectorTab === 1
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    contentHeight: telCol.implicitHeight + 6
                    boundsBehavior: Flickable.DragAndOvershootBounds
                    ScrollBar.vertical: OpalScrollBar {}

                    ColumnLayout {
                        id: telCol
                        width: parent.width - 4
                        spacing: 10

                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            OpalText {
                                text: (app.gpuState.engineLabel || "AlphaRenju 7.0 Apex") + " 算路遥测"
                                size: 12; font.weight: Font.DemiBold; color: ink.secondary
                                Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight
                            }
                            Rectangle {
                                visible: !!tel.bookHit
                                Layout.preferredHeight: 22
                                Layout.preferredWidth: Math.ceil(bkTxt.implicitWidth) + 14
                                radius: 6; clip: true
                                color: Qt.alpha(ink.accent, 0.16)
                                OpalText { id: bkTxt; anchors.centerIn: parent; size: 10.5; font.weight: Font.DemiBold; color: ink.accent; text: "开局记忆" }
                            }
                            Rectangle {
                                readonly property string shortStatus: (tel.bookHit && String(tel.statusText || "").indexOf("开局") >= 0)
                                    ? "8重对称命中"
                                    : String(tel.statusText || "待命")
                                Layout.preferredHeight: 22
                                Layout.preferredWidth: Math.min(126, Math.ceil(stTxt.implicitWidth) + 16)
                                Layout.maximumWidth: 126
                                radius: 6; clip: true
                                color: (tel.statusCode === 3 || tel.statusCode === 4 || tel.statusCode === 2)
                                       ? Qt.alpha(ink.bad, 0.16) : Qt.alpha(ink.good, 0.15)
                                OpalText {
                                    id: stTxt
                                    anchors { fill: parent; leftMargin: 7; rightMargin: 7 }
                                    horizontalAlignment: Text.AlignHCenter
                                    elide: Text.ElideRight
                                    size: 10.5; font.weight: Font.DemiBold
                                    color: (tel.statusCode === 3 || tel.statusCode === 4 || tel.statusCode === 2) ? ink.bad : ink.good
                                    text: parent.shortStatus
                                }
                            }
                        }

                        GridLayout {
                            Layout.fillWidth: true; columns: 4; columnSpacing: 5
                            Repeater {
                                model: [
                                    { k: "深度", v: tel.depth, col: ink.title },
                                    { k: "节点", v: tel.nodes, col: ink.warn },
                                    { k: "吞吐", v: tel.nps,   col: ink.good },
                                    { k: "直觉先验", v: tel.policyPrior || "-", col: ink.accent }
                                ]
                                delegate: OpalCard {
                                    required property var modelData
                                    Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0
                                    implicitHeight: 48; curve: 10; color: ink.wash
                                    ColumnLayout {
                                        anchors { fill: parent; leftMargin: 4; rightMargin: 4 }
                                        spacing: 1
                                        Item { Layout.fillHeight: true }
                                        OpalText { text: modelData.k; size: 10; color: ink.secondary; Layout.alignment: Qt.AlignHCenter }
                                        OpalText { text: modelData.v; size: 11.5; mono: true; font.weight: Font.DemiBold; color: modelData.col; Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight; horizontalAlignment: Text.AlignHCenter }
                                        Item { Layout.fillHeight: true }
                                    }
                                }
                            }
                        }

                        OpalCard {
                            Layout.fillWidth: true; implicitHeight: pvCol.implicitHeight + 16; curve: 10; color: ink.wash
                            ColumnLayout {
                                id: pvCol
                                anchors { fill: parent; margins: 8 }
                                spacing: 4
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 6
                                    OpalText { text: "钟控耗时 / 软预算:"; size: 10.5; color: ink.secondary }
                                    OpalText {
                                        text: tel.budgetText || "-"
                                        mono: true; size: 11; font.weight: Font.DemiBold
                                        color: tel.timeExtended ? ink.warn : ink.good
                                    }
                                    Item { Layout.fillWidth: true }
                                    OpalText { text: "残局预测 " + (tel.movesLeft || "-"); mono: true; size: 10.5; color: ink.secondary }
                                }
                                OpalText {
                                    id: pvLbl
                                    Layout.fillWidth: true
                                    text: "主变推演 (PV): " + tel.pv
                                    mono: true; size: 11.5; wrapMode: Text.Wrap; color: ink.title
                                }
                            }
                        }

                        OpalCard {
                            visible: !!tel.learnMsg
                            Layout.fillWidth: true
                            implicitHeight: learnRow.implicitHeight + 14
                            curve: 10
                            color: Qt.alpha(ink.good, ink.dark ? 0.10 : 0.08)
                            border.color: Qt.alpha(ink.good, ink.dark ? 0.28 : 0.22)
                            RowLayout {
                                id: learnRow
                                anchors { fill: parent; leftMargin: 10; rightMargin: 10; topMargin: 7; bottomMargin: 7 }
                                spacing: 7
                                Rectangle {
                                    Layout.preferredWidth: 7; Layout.preferredHeight: 7; radius: 3.5
                                    Layout.alignment: Qt.AlignVCenter
                                    color: ink.good
                                }
                                OpalText {
                                    Layout.fillWidth: true; Layout.minimumWidth: 0
                                    wrapMode: Text.Wrap; size: 11; color: ink.good; font.weight: Font.Medium
                                    text: tel.learnMsg
                                }
                            }
                        }

                        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

                        // Post-Game Winrate Curve & Analysis Radar
                        RowLayout {
                            Layout.fillWidth: true
                            OpalText { text: "对局胜率走势与复盘雷达"; size: 12; font.weight: Font.DemiBold; color: ink.secondary; Layout.fillWidth: true }
                            OpalButton {
                                glyph: "radar"
                                text: an.analyzing ? "停止分析" : "全盘复盘"
                                primary: !an.analyzing
                                size: 11.5; implicitHeight: 28
                                onClicked: app.analyzeCurrentGame()
                            }
                        }

                        // Interactive Winrate Curve Canvas
                        OpalCard {
                            Layout.fillWidth: true; implicitHeight: 146; curve: 11; color: ink.wash
                            Canvas {
                                id: winCurveCanvas
                                anchors.fill: parent
                                anchors.margins: 8
                                property var movesRef: info.history
                                property int stepRef: info.viewStep
                                property var anRef: an.items
                                onMovesRefChanged: requestPaint()
                                onStepRefChanged: requestPaint()
                                onAnRefChanged: requestPaint()
                                onWidthChanged: requestPaint()
                                onPaint: {
                                    const ctx = getContext("2d")
                                    const W = width, H = height
                                    ctx.clearRect(0, 0, W, H)
                                    // 50% equilibrium line
                                    ctx.strokeStyle = ink.dark ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.12)"
                                    ctx.setLineDash([3, 3])
                                    ctx.beginPath(); ctx.moveTo(0, H * 0.5); ctx.lineTo(W, H * 0.5); ctx.stroke()
                                    ctx.setLineDash([])

                                    const pts = movesRef || []
                                    if (pts.length < 2) {
                                        ctx.fillStyle = ink.secondary
                                        ctx.font = "11px '" + ink.face + "', sans-serif"
                                        ctx.textAlign = "center"
                                        ctx.fillText("落子满 2 手后实时生成黑方胜率走势曲线", W * 0.5, H * 0.54)
                                        return
                                    }
                                    const dx = W / Math.max(1, pts.length - 1)
                                    ctx.beginPath()
                                    for (let i = 0; i < pts.length; i++) {
                                        const x = i * dx
                                        const y = H * (1.0 - Math.max(0.02, Math.min(0.98, pts[i].evalBlack / 100.0)))
                                        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
                                    }
                                    ctx.strokeStyle = String(ink.accent)
                                    ctx.lineWidth = 2.0
                                    ctx.stroke()

                                    // Fill under curve
                                    ctx.lineTo((pts.length - 1) * dx, H)
                                    ctx.lineTo(0, H)
                                    ctx.closePath()
                                    ctx.fillStyle = ink.dark ? "rgba(10, 132, 255, 0.16)" : "rgba(0, 122, 255, 0.12)"
                                    ctx.fill()

                                    // Analysis markers
                                    for (let i = 0; i < pts.length; i++) {
                                        if (pts[i].clsColor && pts[i].classification !== 0 && pts[i].classification !== 2) {
                                            const x = i * dx
                                            const y = H * (1.0 - Math.max(0.02, Math.min(0.98, pts[i].evalBlack / 100.0)))
                                            ctx.fillStyle = pts[i].clsColor
                                            ctx.beginPath(); ctx.arc(x, y, 3.8, 0, Math.PI * 2); ctx.fill()
                                        }
                                    }

                                    // Current viewStep vertical playhead
                                    if (stepRef > 0 && stepRef <= pts.length) {
                                        const sx = (stepRef - 1) * dx
                                        ctx.strokeStyle = "#f5a623"
                                        ctx.lineWidth = 1.5
                                        ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, H); ctx.stroke()
                                    }
                                }
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: function(m) {
                                    const pts = info.history || []
                                    if (pts.length < 2) return
                                    const idx = Math.round(((m.x - 8) / Math.max(1, width - 16)) * (pts.length - 1))
                                    app.jumpToStep(Math.max(1, Math.min(pts.length, idx + 1)))
                                }
                            }
                        }

                        // Analysis Summary Pills
                        RowLayout {
                            visible: !!an.hasData
                            Layout.fillWidth: true; spacing: 5
                            Repeater {
                                model: [
                                    { t: "妙手 " + an.brilliant, c: "#00c7be" },
                                    { t: "稳健 " + an.good,      c: "#30d158" },
                                    { t: "缓手 " + an.inaccuracy, c: "#ffd60a" },
                                    { t: "失误 " + an.mistake,   c: "#ff9f0a" },
                                    { t: "败着 " + an.blunder,   c: "#ff453a" }
                                ]
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true; height: 24; radius: 6
                                    color: Qt.alpha(modelData.c, 0.16)
                                    OpalText { anchors.centerIn: parent; text: modelData.t; size: 10.5; font.weight: Font.DemiBold; color: modelData.c }
                                }
                            }
                        }

                        OpalText {
                            Layout.fillWidth: true; wrapMode: Text.Wrap; size: 11; color: ink.secondary
                            text: "提示：悬停在棋盘上的 AI 热力候选泡上，即可实时预览该点后续 4–8 手主变虚影；点击曲线或棋谱任意步数即可在盘面自由试下变化分支。"
                        }
                    }
                }

                // -------- TAB 2: MOVE RECORD & EXPORT --------
                ColumnLayout {
                    visible: arenaPage.inspectorTab === 2
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true; spacing: 4
                        OpalButton { glyph: "first"; quiet: true; implicitHeight: 28; hint: "开局 (Home)"; onClicked: app.jumpToStep(0) }
                        OpalButton { glyph: "prev";  quiet: true; implicitHeight: 28; hint: "上一步 (←)"; onClicked: app.stepReview(-1) }
                        OpalButton { glyph: "next";  quiet: true; implicitHeight: 28; hint: "下一步 (→)"; onClicked: app.stepReview(1) }
                        OpalButton { glyph: "last";  quiet: true; implicitHeight: 28; hint: "最新 (End)"; onClicked: app.jumpToStep(info.moveCount) }
                        Item { Layout.fillWidth: true }
                        OpalButton { glyph: "copy"; text: "复制"; size: 11.5; implicitHeight: 28; onClicked: app.copyRecordText() }
                    }

                    OpalCard {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        curve: 11
                        color: ink.wash

                        OpalText {
                            visible: info.moveCount === 0
                            anchors.centerIn: parent
                            text: "尚无落子记录"
                            color: ink.muted; size: 12.5
                        }

                        GridView {
                            id: histGrid
                            visible: info.moveCount > 0
                            anchors.fill: parent
                            anchors.margins: 7
                            clip: true
                            cellWidth: Math.floor(width / 3)
                            cellHeight: 30
                            model: info.history
                            ScrollBar.vertical: OpalScrollBar {}
                            delegate: Item {
                                required property var modelData
                                width: histGrid.cellWidth
                                height: histGrid.cellHeight
                                AbstractButton {
                                    anchors.fill: parent; anchors.margins: 2
                                    readonly property bool cur: modelData.step === info.viewStep
                                    onClicked: app.jumpToStep(modelData.step)
                                    background: Rectangle {
                                        radius: 6
                                        color: parent.cur ? ink.selected : (parent.hovered ? ink.hover : ink.card)
                                        border.width: parent.cur ? 1.2 : 1
                                        border.color: parent.cur ? ink.accent : ink.hair
                                    }
                                    contentItem: RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 6; anchors.rightMargin: 5; spacing: 4
                                        Rectangle {
                                            Layout.preferredWidth: 7; Layout.preferredHeight: 7; radius: 3.5
                                            color: modelData.color === 1 ? "#1d1d1f" : "#ffffff"
                                            border.width: 1; border.color: modelData.color === 1 ? (ink.dark ? "#88ffffff" : "#50808080") : "#50808080"
                                        }
                                        OpalText {
                                            Layout.fillWidth: true; mono: true; size: 11
                                            text: modelData.step + "." + modelData.coord
                                            color: parent.parent.cur ? ink.link : ink.title
                                            font.weight: parent.parent.cur ? Font.DemiBold : Font.Normal
                                        }
                                        Rectangle {
                                            visible: !!modelData.clsColor && modelData.classification !== 0 && modelData.classification !== 2
                                            width: 6; height: 6; radius: 3
                                            color: modelData.clsColor || "transparent"
                                        }
                                    }
                                }
                            }
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true; spacing: 6
                        OpalButton {
                            Layout.fillWidth: true; primary: true; glyph: "save"
                            text: "手动保存当前对局至棋谱库 (" + info.moveCount + " 手)"
                            size: 12; implicitHeight: 33
                            onClicked: app.saveCurrentGameToLibrary()
                        }
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            OpalButton { Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0; glyph: "import"; text: "导入 SGF"; size: 11.5; implicitHeight: 31; onClicked: app.importSgfDialog() }
                            OpalButton { Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0; glyph: "export"; text: "导出 SGF"; size: 11.5; implicitHeight: 31; onClicked: app.exportSgfDialog() }
                            OpalButton { Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.minimumWidth: 0; glyph: "image";  text: "棋谱海报"; size: 11.5; implicitHeight: 31; onClicked: app.exportPosterDialog() }
                        }
                    }
                }
            }
        }
}
