import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window
import "opal"

ApplicationWindow {
    id: desk
    objectName: "tianyuanMainWindow"
    width: 1320
    height: 840
    minimumWidth: 960
    minimumHeight: 640
    visible: true
    title: "天元 · 国际连珠 AI"
    flags: Qt.Window | Qt.FramelessWindowHint | Qt.WindowMinMaxButtonsHint | Qt.WindowSystemMenuHint
    color: ink.base

    OpalStyle { id: ink }

    readonly property alias plate: ambient
    readonly property alias contentPlane: windowContent
    readonly property var sections: [
        { page: 0, title: "对弈舞台", glyph: "arena" },
        { page: 1, title: "棋谱与复盘库", glyph: "library" },
        { page: 2, title: "规则与 26 开局", glyph: "academy" }
    ]

    // page: 0=Arena, 1=Library, 2=Academy, -1=Preferences (HoshiToolbox Full-Page Settings)
    property int page: 0
    property int preferencePane: 0
    property var trail: [0]
    property int cursor: 0
    property int _preSettingsPage: 0

    readonly property bool focusMode: !!app.options.focusMode && page === 0
    readonly property bool compact: width < 1040 || app.options.rail === "icons"
    readonly property bool railOff: focusMode || app.options.rail === "hidden"
    readonly property bool maximized: visibility === Window.Maximized
    readonly property string heading: {
        if (page === -1) return "设置"
        const s = sections.find(it => it.page === page)
        return s ? s.title : "天元 · 国际连珠 AI"
    }

    property string toastTone: "info"

    function nav(p) {
        if (p !== -1 && (p < 0 || p > 2)) return
        if (page === p) return
        trail = trail.slice(0, cursor + 1).concat([p]).slice(-60)
        cursor = trail.length - 1
        _applyPage()
    }
    function _applyPage() {
        page = trail[cursor]
        pageHost.forceActiveFocus()
        if (!ink.reduced) arrivalAnim.restart()
    }
    function visit(step) {
        if (cursor + step >= 0 && cursor + step < trail.length) {
            cursor += step
            _applyPage()
        }
    }
    function settingsAt(pane) {
        preferencePane = pane
        if (page !== -1) _preSettingsPage = page
        nav(-1)
    }
    function railCycle() {
        if (app.options.focusMode) { app.setOption("focusMode", false); return }
        if (width < 1040) {
            app.setOption("rail", railOff ? "icons" : "hidden")
        } else {
            const next = railOff ? "full" : compact ? "hidden" : "icons"
            app.setOption("rail", next)
        }
    }
    function zoom() {
        if (maximized) showNormal(); else showMaximized()
    }
    readonly property bool paletteOpen: !!(paletteLoader.item && paletteLoader.item.visible)
    readonly property bool shortcutsOpen: !!(shortcutsLoader.item && shortcutsLoader.item.visible)
    readonly property bool gameEndOpen: !!(gameEndLoader.item && gameEndLoader.item.visible)

    function openPalette() {
        if (paletteOpen) { paletteLoader.item.close(); return }
        if (!paletteLoader.active) { paletteLoader.active = true; return }
        if (paletteLoader.item) paletteLoader.item.openPalette()
    }
    function openSettings() {
        if (page === -1) {
            nav(_preSettingsPage >= 0 ? _preSettingsPage : 0)
        } else {
            _preSettingsPage = page
            nav(-1)
        }
    }
    function openShortcuts() {
        if (shortcutsOpen) { shortcutsLoader.item.close(); return }
        if (!shortcutsLoader.active) { shortcutsLoader.active = true; return }
        if (shortcutsLoader.item) shortcutsLoader.item.open()
    }
    function showNotice(msg, tone) {
        toastTone = tone || "info"
        noticeText.text = msg
        noticeBox.shown = true
        hideToastTimer.restart()
    }

    onClosing: app.shutdown()

    property string _pendingEndTitle: ""
    property string _pendingEndBody: ""

    Connections {
        target: app
        function onToast(message, tone) { desk.showNotice(message, tone) }
        function onGameEnded(title, body, _learnSummary) {
            desk._pendingEndTitle = title
            desk._pendingEndBody = body
            if (!gameEndLoader.active) { gameEndLoader.active = true; return }
            if (gameEndLoader.item) gameEndLoader.item.showResult(title, body)
        }
    }

    Item {
        id: windowContent
        anchors.fill: parent

        // Atmospheric macOS Tahoe canvas + Lazy 4-Theme Scene Backdrop + Ambient Prism Plate
        Rectangle {
            anchors.fill: parent
            color: ink.surface

            Loader {
                anchors.fill: parent
                active: ink.sceneTheme !== "opal"
                source: "opal/OpalThemeBackdrop.qml"
            }

            Rectangle {
                anchors.fill: parent
                visible: ink.sceneTheme === "opal"
                opacity: ink.dark ? 0.55 : 0.72
                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0.0; color: Qt.alpha(ink.ambientPrimary, ink.dark ? 0.08 : 0.055) }
                    GradientStop { position: 0.45; color: "transparent" }
                    GradientStop { position: 1.0; color: Qt.alpha(ink.ambientSecondary, ink.dark ? 0.06 : 0.045) }
                }
            }

            Item {
                id: ambient
                visible: false
                anchors.fill: parent
                Rectangle {
                    anchors.fill: parent
                    gradient: Gradient {
                        GradientStop { position: 0.0;  color: Qt.tint(ink.surface, Qt.alpha(ink.ambientPrimary, ink.dark ? 0.34 : 0.28)) }
                        GradientStop { position: 0.36; color: Qt.tint(ink.base,    Qt.alpha(ink.ambientPrimary, ink.dark ? 0.14 : 0.11)) }
                        GradientStop { position: 0.72; color: ink.base }
                        GradientStop { position: 1.0;  color: Qt.tint(ink.surface, Qt.alpha(ink.ambientSecondary, ink.dark ? 0.24 : 0.18)) }
                    }
                }
                Rectangle {
                    anchors.fill: parent
                    gradient: Gradient {
                        orientation: Gradient.Horizontal
                        GradientStop { position: 0.0; color: Qt.alpha(ink.ambientPrimary, ink.dark ? 0.16 : 0.10) }
                        GradientStop { position: 0.5; color: "transparent" }
                        GradientStop { position: 1.0; color: Qt.alpha(ink.ambientSecondary, ink.dark ? 0.14 : 0.09) }
                    }
                }
            }

            Rectangle { width: parent.width; height: 1; color: ink.hair }
        }

        // Top Window Drag Strip
        MouseArea {
            width: parent.width; height: 64
            onPressed: function(mouse) { if (mouse.button === Qt.LeftButton) desk.startSystemMove() }
            onDoubleClicked: desk.zoom()
        }

        // Left Collapsible Liquid Glass Navigation Rail
        OpalRail {
            id: rail
            anchors { left: parent.left; top: parent.top; bottom: parent.bottom; margins: 9 }
            width: desk.railOff ? 0 : desk.compact ? 62 : (dragWidth || app.options.sidebar)
            visible: width > 1
            clip: true
            Behavior on width {
                enabled: !rail.dragging && !ink.reduced
                NumberAnimation { duration: ink.duration(260); easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier }
            }
        }

        // Authentic macOS Traffic Lights with Canvas Hover Glyphs
        Row {
            id: lights
            x: desk.compact && !desk.railOff ? 14 : 22
            y: 26
            spacing: desk.compact && !desk.railOff ? 6 : 8
            z: 10
            HoverHandler { id: lightsHover }
            readonly property bool showGlyphs: lightsHover.hovered
            readonly property bool vibrant: desk.active || lightsHover.hovered
            Repeater {
                model: [
                    { fill: "#ff5f57", press: "#df4840", rim: "#e0443e", glyph: "#520000", label: "关闭窗口" },
                    { fill: "#febc2e", press: "#d99b18", rim: "#dea123", glyph: "#7a4600", label: "最小化" },
                    { fill: "#28c840", press: "#1fa833", rim: "#1aab29", glyph: "#005a00", label: "切换最大化" }
                ]
                delegate: AbstractButton {
                    id: lightBtn
                    required property int index
                    required property var modelData
                    width: 12; height: 12
                    objectName: "trafficLight" + index
                    Accessible.name: modelData.label
                    hoverEnabled: true
                    onClicked: {
                        if (index === 0) desk.close()
                        else if (index === 1) desk.showMinimized()
                        else desk.zoom()
                    }
                    scale: lightBtn.pressed && !ink.reduced ? 0.95 : 1.0
                    Behavior on scale { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(100); easing.type: Easing.OutCubic } }
                    background: Rectangle {
                        radius: 6
                        color: lightBtn.pressed
                            ? lightBtn.modelData.press
                            : (lights.vibrant ? lightBtn.modelData.fill : (ink.dark ? "#3d3d43" : "#d1d1d6"))
                        border.width: 0.5
                        border.color: lights.vibrant ? lightBtn.modelData.rim : (ink.dark ? "#20ffffff" : "#18000000")
                        Behavior on color { enabled: !ink.reduced; ColorAnimation { duration: 120 } }
                    }
                    contentItem: Loader {
                        anchors.fill: parent
                        active: lights.showGlyphs || lightBtn.visualFocus
                        sourceComponent: Component {
                            Canvas {
                                id: lightGlyph
                                anchors.fill: parent
                                opacity: (lights.showGlyphs || lightBtn.visualFocus) ? 1.0 : 0.0
                                Behavior on opacity { enabled: !ink.reduced; NumberAnimation { duration: 110; easing.type: Easing.OutCubic } }
                                readonly property bool isMax: desk.maximized
                                onIsMaxChanged: requestPaint()
                                onOpacityChanged: if (opacity > 0.01) requestPaint()
                                Component.onCompleted: requestPaint()
                                onPaint: {
                                    const ctx = getContext("2d")
                                    const w = width, h = height
                                    const cx = w * 0.5, cy = h * 0.5
                                    ctx.clearRect(0, 0, w, h)
                                    ctx.strokeStyle = lightBtn.modelData.glyph
                                    ctx.fillStyle = lightBtn.modelData.glyph
                                    ctx.lineWidth = 1.25
                                    ctx.lineCap = "round"
                                    ctx.lineJoin = "round"
                                    if (lightBtn.index === 0) {
                                        const r = 2.65
                                        ctx.beginPath()
                                        ctx.moveTo(cx - r, cy - r); ctx.lineTo(cx + r, cy + r)
                                        ctx.moveTo(cx + r, cy - r); ctx.lineTo(cx - r, cy + r)
                                        ctx.stroke()
                                    } else if (lightBtn.index === 1) {
                                        ctx.beginPath()
                                        ctx.moveTo(cx - 3.1, cy); ctx.lineTo(cx + 3.1, cy)
                                        ctx.stroke()
                                    } else {
                                        const o = 2.95, s = 3.1
                                        ctx.beginPath()
                                        if (!lightGlyph.isMax) {
                                            ctx.moveTo(cx - o, cy - o)
                                            ctx.lineTo(cx - o + s, cy - o)
                                            ctx.lineTo(cx - o, cy - o + s)
                                            ctx.closePath()
                                            ctx.moveTo(cx + o, cy + o)
                                            ctx.lineTo(cx + o - s, cy + o)
                                            ctx.lineTo(cx + o, cy + o - s)
                                            ctx.closePath()
                                        } else {
                                            ctx.moveTo(cx - 0.5, cy - 0.5)
                                            ctx.lineTo(cx - 0.5 - s, cy - 0.5)
                                            ctx.lineTo(cx - 0.5, cy - 0.5 - s)
                                            ctx.closePath()
                                            ctx.moveTo(cx + 0.5, cy + 0.5)
                                            ctx.lineTo(cx + 0.5 + s, cy + 0.5)
                                            ctx.lineTo(cx + 0.5, cy + 0.5 + s)
                                            ctx.closePath()
                                        }
                                        ctx.fill()
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Right Main Workspace Area
        Item {
            id: mainArea
            anchors {
                left: rail.right; right: parent.right; top: parent.top; bottom: parent.bottom
                leftMargin: desk.railOff ? 8 : 10
            }

            // Floating Liquid Glass Navigation Capsule [Rail | Back | Forward]
            OpalGlass {
                x: toolbar.x - 4; y: 13; width: 118; height: 38; curve: 19
                region: Qt.rect(mainArea.x + x, y, width, height)
            }

            RowLayout {
                id: toolbar
                anchors {
                    left: parent.left
                    leftMargin: (desk.railOff || desk.compact) ? Math.max(0, 99 - mainArea.x) : 4
                    right: parent.right
                    rightMargin: 18
                    top: parent.top
                }
                height: 64
                spacing: 6

                OpalButton {
                    objectName: "toggleRailBtn"
                    glyph: "rail"; quiet: true; iconSize: 19; curve: 16; implicitHeight: 32
                    hint: "切换侧栏 (Ctrl+B)"
                    onClicked: desk.railCycle()
                }
                OpalButton {
                    glyph: "back"; quiet: true; curve: 16; implicitHeight: 32
                    hint: "后退 (Alt+←)"
                    enabled: desk.cursor > 0
                    onClicked: desk.visit(-1)
                }
                OpalButton {
                    glyph: "forward"; quiet: true; curve: 16; implicitHeight: 32
                    hint: "前进 (Alt+→)"
                    enabled: desk.cursor + 1 < desk.trail.length
                    onClicked: desk.visit(1)
                }

                OpalText {
                    text: desk.heading
                    size: 18; font.weight: Font.DemiBold
                    Layout.leftMargin: 10
                }

                // Engine Elo & GPU Telemetry Pills (proper Layout.preferredWidth + vector bolt -> ZERO overlap!)
                Rectangle {
                    visible: desk.width >= 1180 && !dynamicIslandLoader.islandVisible
                    Layout.leftMargin: 4
                    Layout.preferredHeight: 24
                    Layout.preferredWidth: Math.ceil(genBadgeRow.implicitWidth) + 18
                    Layout.minimumWidth: Layout.preferredWidth
                    radius: 12
                    color: Qt.alpha((app.gpuState.active || app.gpuState.warming) ? ink.accent : ink.good, ink.dark ? 0.18 : 0.11)
                    border.width: 1; border.color: Qt.alpha((app.gpuState.active || app.gpuState.warming) ? ink.accent : ink.good, 0.30)
                    RowLayout {
                        id: genBadgeRow
                        anchors.centerIn: parent
                        spacing: 5
                        OpalText {
                            text: (app.gpuState.engineLabel || "AlphaRenju 7.0 Apex") + " · Elo " + app.labState.latestElo
                            size: 11; mono: true; font.weight: Font.DemiBold
                            color: (app.gpuState.active || app.gpuState.warming) ? ink.link : ink.good
                        }
                    }
                }

                Rectangle {
                    visible: desk.width >= 1300 && !!app.gpuState.available && !dynamicIslandLoader.islandVisible
                    Layout.preferredHeight: 24
                    Layout.preferredWidth: Math.ceil(gpuPillRow.implicitWidth) + 18
                    Layout.minimumWidth: Layout.preferredWidth
                    radius: 12
                    color: Qt.alpha(app.gpuState.active ? ink.good : ink.muted, ink.dark ? 0.15 : 0.10)
                    border.width: 1; border.color: Qt.alpha(app.gpuState.active ? ink.good : ink.muted, 0.28)
                    RowLayout {
                        id: gpuPillRow
                        anchors.centerIn: parent
                        spacing: 4
                        RenjuIcon {
                            visible: !!app.gpuState.active
                            name: "bolt"
                            size: 11
                            tone: ink.good
                        }
                        OpalText {
                            text: (app.gpuState.shortName || "GPU")
                                  + (app.gpuState.active
                                      ? (app.gpuState.isNvidia && (app.gpuState.vramUsedMb > 0 || app.gpuState.utilPct > 0)
                                          ? (" · " + (app.gpuState.utilPct || 0) + "% · " + ((app.gpuState.vramUsedMb || 0) / 1024).toFixed(1) + "/" + Math.max(1, Math.round((app.gpuState.vramTotalMb || 12226) / 1024)) + "GB")
                                          : (" · " + (app.gpuState.precision || "DirectML FP16") + (app.gpuState.vramTotalMb >= 512 ? (" · " + Math.max(1, Math.round(app.gpuState.vramTotalMb / 1024)) + "GB") : "")))
                                      : " (CPU)")
                            size: 10.5; mono: true; font.weight: Font.DemiBold
                            color: app.gpuState.active ? ink.good : ink.secondary
                        }
                    }
                }

                // Flexible Center Slot hosting Apple Dynamic Island (mathematically zero overlap at any window width!)
                Item {
                    id: islandSlot
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    Layout.fillHeight: true

                    Loader {
                        id: dynamicIslandLoader
                        anchors.centerIn: parent
                        readonly property real maxSlotWidth: Math.max(0, islandSlot.width - 12)
                        readonly property bool wantActive: maxSlotWidth >= 196 && (
                            !!(app.boardState && app.boardState.aiThinking)
                            || !!(app.gpuState && app.gpuState.warming)
                            || !!(app.analysisState && app.analysisState.running)
                            || !!(app.cricketState && app.cricketState.running)
                        )
                        readonly property bool islandActive: !!(item && item.hasActivity)
                        readonly property bool islandVisible: !!(item && item.visible)
                        property bool everShown: false
                        onWantActiveChanged: if (wantActive) everShown = true
                        active: wantActive || everShown
                        source: "opal/OpalDynamicIsland.qml"
                    }
                }

                // macOS Spotlight Search Pill (Ctrl+K)
                AbstractButton {
                    id: searchPill
                    objectName: "commandPaletteBtn"
                    Accessible.name: "搜索命令、26 开局与 300 职业名局"
                    readonly property bool compactPill: desk.width < 1140 || dynamicIslandLoader.islandVisible
                    Layout.preferredWidth: compactPill ? 108 : 208
                    Layout.preferredHeight: 36
                    leftPadding: 12; rightPadding: 8; topPadding: 0; bottomPadding: 0
                    hoverEnabled: true
                    onClicked: desk.openPalette()
                    scale: searchPill.pressed && !ink.reduced ? 0.985 : 1.0
                    Behavior on scale { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(110); easing.type: Easing.OutCubic } }
                    background: Rectangle {
                        radius: 18
                        color: searchPill.pressed ? ink.hover : searchPill.hovered ? ink.card : ink.wash
                        border.width: 1
                        border.color: searchPill.visualFocus ? ink.accent : (searchPill.hovered ? ink.border : ink.hair)
                        Behavior on color { ColorAnimation { duration: ink.duration(130) } }
                    }
                    contentItem: RowLayout {
                        spacing: 8
                        RenjuIcon { name: "search"; size: 15; tone: ink.secondary }
                        OpalText { visible: !searchPill.compactPill; Layout.fillWidth: true; text: "搜索命令、开局或名局..."; size: 12.5; color: ink.secondary }
                        Item { visible: searchPill.compactPill; Layout.fillWidth: true }
                        Rectangle {
                            radius: 7; height: 22; Layout.preferredWidth: kLbl.implicitWidth + 14
                            color: ink.dark ? "#20ffffff" : "#100c1426"
                            border.width: 1; border.color: ink.hair
                            OpalText { id: kLbl; anchors.centerIn: parent; text: "Ctrl K"; size: 11; color: ink.secondary; font.weight: Font.Medium }
                        }
                    }
                }

                OpalButton {
                    visible: desk.page === 0 && !desk.focusMode
                    glyph: "inspector"; quiet: true
                    active: !!app.options.inspectorOpen
                    hint: "展开/收起右侧控制面板 (Ctrl+I)"
                    onClicked: app.toggleInspector()
                }
                OpalButton {
                    visible: desk.page === 0
                    glyph: "focus"; quiet: true
                    active: desk.focusMode
                    hint: desk.focusMode ? "退出禅意专注模式 (F)" : "禅意专注模式 (F)"
                    onClicked: app.toggleFocusMode()
                }
                OpalButton {
                    glyph: "keyboard"; quiet: true
                    hint: "快捷键速查 (Ctrl+/)"
                    onClicked: desk.openShortcuts()
                }
                OpalButton {
                    glyph: "settings"; quiet: true
                    active: desk.page === -1
                    hint: "偏好设置 (Ctrl+,)"
                    onClicked: desk.openSettings()
                }
            }

            // Main Page Container (0=Arena, 1=Library, 2=Academy, -1=Preferences)
            FocusScope {
                id: pageHost
                focus: true
                anchors { top: toolbar.bottom; bottom: parent.bottom; left: parent.left; right: parent.right }
                clip: true
                layer.enabled: arrivalAnim.running

                ParallelAnimation {
                    id: arrivalAnim
                    NumberAnimation {
                        target: pageHost; property: "opacity"
                        from: 0.45; to: 1.0
                        duration: ink.duration(220)
                        easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier
                    }
                    NumberAnimation {
                        target: pageHost; property: "anchors.topMargin"
                        from: 8; to: 0
                        duration: ink.duration(220)
                        easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier
                    }
                }

                ArenaPage { anchors.fill: parent; visible: desk.page === 0 }
                Loader {
                    id: libLoader; anchors.fill: parent; property bool opened: false
                    active: desk.page === 1 || opened; visible: desk.page === 1; onLoaded: opened = true
                    source: "LibraryPage.qml"
                }
                Loader {
                    id: acadLoader; anchors.fill: parent; property bool opened: false
                    active: desk.page === 2 || opened; visible: desk.page === 2; onLoaded: opened = true
                    source: "AcademyPage.qml"
                }
                Loader {
                    id: prefsLoader; anchors.fill: parent; property bool opened: false
                    active: desk.page === -1 || opened; visible: desk.page === -1; onLoaded: opened = true
                    source: "PreferencesPage.qml"
                }
            }
        }
    }

    // ==================== LAZY-LOADED MODAL SHEETS ====================
    Loader {
        id: paletteLoader
        active: false
        source: "opal/CommandPalette.qml"
        onLoaded: item.openPalette()
    }
    Loader {
        id: shortcutsLoader
        active: false
        source: "opal/ShortcutsSheet.qml"
        onLoaded: item.open()
    }
    Loader {
        id: gameEndLoader
        active: false
        sourceComponent: Component {
            OpalSheet {
                id: gameEndSheet
                objectName: "gameEndSheet"
                padding: 22
                width: Math.min(Math.max(500, endBtnRow.implicitWidth + 44), desk.width - 48)
                implicitHeight: endCol.implicitHeight + 44
                function showResult(title, body) {
                    endTitle.text = title
                    endBody.text = body
                    open()
                }
                Component.onCompleted: showResult(desk._pendingEndTitle, desk._pendingEndBody)
                ColumnLayout {
                    id: endCol
                    anchors.fill: parent
                    spacing: 14
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 12
                        OpalText {
                            id: endTitle
                            size: 18
                            font.weight: Font.Bold
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            elide: Text.ElideRight
                        }
                        OpalButton {
                            glyph: "close"
                            quiet: true
                            iconSize: 15
                            implicitWidth: 30
                            implicitHeight: 30
                            curve: 15
                            hint: "关闭"
                            onClicked: gameEndSheet.close()
                        }
                    }
                    OpalText {
                        id: endBody
                        Layout.fillWidth: true
                        Layout.bottomMargin: 2
                        wrapMode: Text.Wrap
                        size: 13.5
                        color: ink.secondary
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        height: 1
                        color: ink.hair
                    }
                    RowLayout {
                        id: endBtnRow
                        Layout.fillWidth: true
                        spacing: 8
                        OpalButton {
                            text: "留盘复盘"
                            size: 12.5
                            implicitHeight: 34
                            onClicked: gameEndSheet.close()
                        }
                        Item {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 8
                        }
                        OpalButton {
                            glyph: "save"
                            iconSize: 15
                            text: "保存棋谱"
                            size: 12.5
                            implicitHeight: 34
                            onClicked: app.saveCurrentGameToLibrary()
                        }
                        OpalButton {
                            glyph: "radar"
                            iconSize: 15
                            text: "全盘复盘"
                            size: 12.5
                            implicitHeight: 34
                            onClicked: { gameEndSheet.close(); app.analyzeCurrentGame() }
                        }
                        OpalButton {
                            glyph: "refresh"
                            iconSize: 15
                            text: "再来一局"
                            size: 12.5
                            implicitHeight: 34
                            primary: true
                            onClicked: { gameEndSheet.close(); app.startNewGame("") }
                        }
                    }
                }
            }
        }
    }

    // ==================== GLOBAL DRAG & DROP ISLAND ====================
    DropArea {
        id: dropZone
        anchors.fill: parent
        onEntered: function(drag) { drag.accepted = drag.hasUrls }
        onDropped: function(drop) {
            if (drop.hasUrls && drop.urls.length > 0) {
                app.importFilePath(String(drop.urls[0]))
                drop.acceptProposedAction()
            }
        }
        Loader {
            active: dropZone.containsDrag
            anchors.fill: parent
            z: 30
            sourceComponent: Component {
                Rectangle {
                    color: ink.dark ? "#54000000" : "#220c1830"
                    Item {
                        id: dropCard
                        anchors.centerIn: parent
                        width: 344; height: 152
                        OpalGlass {
                            anchors.fill: parent; sampleContent: true; frosted: true; curve: 24
                            veilOpacity: ink.dark ? 0.78 : 0.86
                            region: Qt.rect(dropCard.x, dropCard.y, dropCard.width, dropCard.height)
                        }
                        Rectangle {
                            anchors.fill: parent; anchors.margins: 8; radius: 18
                            color: "transparent"; border.width: 1.5; border.color: Qt.alpha(ink.accent, 0.72)
                        }
                        ColumnLayout {
                            anchors.centerIn: parent; spacing: 9
                            Rectangle {
                                Layout.alignment: Qt.AlignHCenter; width: 48; height: 48; radius: 14; color: ink.selected
                                RenjuIcon { anchors.centerIn: parent; name: "import"; size: 24; tone: ink.accent }
                            }
                            OpalText { Layout.alignment: Qt.AlignHCenter; text: "松开导入棋谱文件"; size: 17; font.weight: Font.DemiBold }
                            OpalText { Layout.alignment: Qt.AlignHCenter; text: "支持 .sgf / .ren / .txt 棋谱快速载入复盘"; size: 12.5; color: ink.secondary }
                        }
                    }
                }
            }
        }
    }

    // ==================== FLOATING LIQUID GLASS TOAST ====================
    Item {
        id: noticeBox
        z: 40
        property bool shown: false
        visible: opacity > 0.01
        anchors.horizontalCenter: parent.horizontalCenter
        y: parent.height - height - (desk.page === 0 ? 68 : 24) + (shown ? 0 : 12)
        width: Math.min(desk.width - 100, noticeRow.implicitWidth + 44)
        height: 42
        opacity: shown ? 1.0 : 0.0
        scale: shown ? 1.0 : 0.97

        Behavior on opacity { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(170); easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier } }
        Behavior on scale   { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(180); easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier } }
        Behavior on y       { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(210); easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier } }

        OpalGlass {
            anchors.fill: parent; sampleContent: true; frosted: true; curve: 21
            veilOpacity: ink.dark ? 0.82 : 0.88
            region: Qt.rect(noticeBox.x, noticeBox.y, noticeBox.width, noticeBox.height)
        }
        RowLayout {
            id: noticeRow
            anchors.centerIn: parent
            spacing: 8
            Rectangle {
                width: 8; height: 8; radius: 4
                color: desk.toastTone === "good" ? ink.good : (desk.toastTone === "error" ? ink.bad : (desk.toastTone === "warn" ? ink.warn : ink.accent))
            }
            OpalText { id: noticeText; size: 13; font.weight: Font.Medium }
        }
        Timer { id: hideToastTimer; interval: 3600; onTriggered: noticeBox.shown = false }
    }

    // ==================== GLOBAL SHORTCUTS ====================
    readonly property bool modalOpen: paletteOpen || shortcutsOpen || gameEndOpen
    Shortcut { sequence: "Ctrl+K"; onActivated: { if (shortcutsOpen) shortcutsLoader.item.close(); desk.openPalette() } }
    Shortcut { sequence: "Ctrl+/"; enabled: !paletteOpen; onActivated: desk.openShortcuts() }
    Shortcut { sequence: "Ctrl+,"; enabled: !paletteOpen; onActivated: desk.openSettings() }
    Shortcut { sequence: "Ctrl+B"; enabled: !modalOpen; onActivated: desk.railCycle() }
    Shortcut { sequence: "Ctrl+I"; enabled: !modalOpen && desk.page === 0; onActivated: app.toggleInspector() }
    Shortcut { sequence: "Ctrl+1"; enabled: !modalOpen; onActivated: desk.nav(0) }
    Shortcut { sequence: "Ctrl+2"; enabled: !modalOpen; onActivated: desk.nav(1) }
    Shortcut { sequence: "Ctrl+3"; enabled: !modalOpen; onActivated: desk.nav(2) }
    Shortcut { sequence: "Alt+Left";  enabled: !modalOpen; onActivated: desk.visit(-1) }
    Shortcut { sequence: "Alt+Right"; enabled: !modalOpen; onActivated: desk.visit(1) }
    Shortcut { sequence: "Ctrl+N"; enabled: !modalOpen; onActivated: { desk.nav(0); app.startNewGame("") } }
    Shortcut { sequence: "Ctrl+Z"; enabled: !modalOpen && desk.page === 0; onActivated: app.undoMove() }
    Shortcut { sequence: "Ctrl+S"; enabled: !modalOpen; onActivated: app.saveCurrentGameToLibrary() }
    Shortcut { sequence: "F"; enabled: !modalOpen && desk.page === 0; onActivated: app.toggleFocusMode() }
    Shortcut { sequence: "H"; enabled: !modalOpen && desk.page === 0; onActivated: app.requestHint() }
    Shortcut { sequence: "Home"; enabled: !modalOpen && desk.page === 0; onActivated: app.jumpToStep(0) }
    Shortcut { sequence: "End";  enabled: !modalOpen && desk.page === 0; onActivated: app.jumpToStep(app.arenaInfo.moveCount) }

    // ==================== 8-EDGE NATIVE WINDOW RESIZE HANDLES ====================
    Repeater {
        model: [
            Qt.LeftEdge, Qt.RightEdge, Qt.TopEdge, Qt.BottomEdge,
            Qt.TopEdge | Qt.LeftEdge, Qt.TopEdge | Qt.RightEdge,
            Qt.BottomEdge | Qt.LeftEdge, Qt.BottomEdge | Qt.RightEdge
        ]
        delegate: MouseArea {
            required property int modelData
            required property int index
            visible: !desk.maximized
            z: 100
            width: (modelData & (Qt.LeftEdge | Qt.RightEdge)) ? 6 : desk.width
            height: (modelData & (Qt.TopEdge | Qt.BottomEdge)) ? 6 : desk.height
            x: (modelData & Qt.RightEdge) ? desk.width - width : 0
            y: (modelData & Qt.BottomEdge) ? desk.height - height : 0
            cursorShape: [
                Qt.SizeHorCursor, Qt.SizeHorCursor, Qt.SizeVerCursor, Qt.SizeVerCursor,
                Qt.SizeFDiagCursor, Qt.SizeBDiagCursor, Qt.SizeBDiagCursor, Qt.SizeFDiagCursor
            ][index]
            onPressed: desk.startSystemResize(modelData)
        }
    }
}
