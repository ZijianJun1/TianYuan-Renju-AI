import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// HoshiToolbox Spotlight Command Palette (Ctrl+K)
// Instant 4-Theme Hot-Switch + Commands + 26 RIF Openings + 300 World Pro Classics Live Search!
OpalSheet {
    id: spotPopup
    objectName: "opalSpotlight"
    width: Math.min(640, desk.width - 80)
    height: Math.min(desk.height - 96, 512)
    padding: 0

    property string query: ""
    property int selIdx: 0

    readonly property var quickCommands: [
        { title: "热切换主题：欧泊 · 极简白", sub: "天元液态玻璃 · 澄澈通透", group: "主题切换", glyph: "sparkles", kbd: "", action: () => { app.setOption("sceneTheme", "opal"); app.setOption("mode", "auto"); app.setOption("accent", "blue"); desk.showNotice("已热切换至「欧泊 · 极简白」", "good") } },
        { title: "热切换主题：星海 · 原生", sub: "深邃星穹极光 · 闪烁星辰玻璃", group: "主题切换", glyph: "sparkles", kbd: "", action: () => { app.setOption("sceneTheme", "starsea"); app.setOption("mode", "auto"); app.setOption("accent", "blue"); desk.showNotice("已热切换至「星海 · 原生」", "good") } },
        { title: "热切换主题：晴空樱花", sub: "京都春晴飘樱 · 柔粉奶霜透光", group: "主题切换", glyph: "sparkles", kbd: "", action: () => { app.setOption("sceneTheme", "sakura"); app.setOption("mode", "auto"); app.setOption("accent", "rose"); desk.showNotice("已热切换至「晴空樱花」", "good") } },
        { title: "热切换主题：素简 · 昼夜", sub: "画廊黑白极简 · 随昼夜自动换幕", group: "主题切换", glyph: "sparkles", kbd: "", action: () => { app.setOption("sceneTheme", "monochrome"); app.setOption("mode", "auto"); app.setOption("accent", "graphite"); desk.showNotice("已热切换至「素简 · 昼夜」", "good") } },
        { title: "开始新对局", sub: "清空棋盘并按当前规则重新开局", group: "快捷命令", glyph: "refresh", kbd: "Ctrl+N", action: () => { desk.nav(0); app.startNewGame("") } },
        { title: "召唤 AI 支招", sub: "AlphaRenju 7.0 Apex 实时推荐当前最佳着法", group: "快捷命令", glyph: "sparkles", kbd: "H", action: () => { desk.nav(0); app.requestHint() } },
        { title: "全盘复盘雷达分析", sub: "逐手计算胜率曲线与妙手/败着/漏杀", group: "快捷命令", glyph: "radar", kbd: "", action: () => app.analyzeCurrentGame() },
        { title: "切换禅意专注模式", sub: "隐藏侧栏与检查器，沉浸式大棋盘对弈", group: "快捷命令", glyph: "focus", kbd: "F", action: () => { desk.nav(0); app.toggleFocusMode() } },
        { title: "对弈舞台", sub: "人机对弈 · 双人轮流 · AI 斗蛐蛐", group: "导航", glyph: "arena", kbd: "Ctrl+1", action: () => desk.nav(0) },
        { title: "棋谱与复盘库（300 职业名局）", sub: "浏览世锦赛名局、导入导出 SGF 与高清海报", group: "导航", glyph: "library", kbd: "Ctrl+2", action: () => desk.nav(1) },
        { title: "规则与 26 开局殿堂", sub: "RIF 禁手交互实测与 26 局开局图鉴", group: "导航", glyph: "academy", kbd: "Ctrl+3", action: () => desk.nav(2) },
        { title: "打开偏好设置与主题画廊", sub: "旗舰主题、棋盘材质、音效与算力配置", group: "设置", glyph: "settings", kbd: "Ctrl+,", action: () => desk.settingsAt(0) },
        { title: "切换深色 / 浅色 / 跟随主题", sub: "当前模式：" + app.options.mode, group: "快捷命令", glyph: "moon", kbd: "", action: () => {
            const cycle = { auto: "dark", dark: "light", light: "auto" }
            app.setOption("mode", cycle[app.options.mode] || "auto")
        }},
        { title: "保存当前对局至棋谱库", sub: "手动归档至本地 SQLite 复盘库", group: "快捷命令", glyph: "save", kbd: "Ctrl+S", action: () => app.saveCurrentGameToLibrary() },
        { title: "导出标准 SGF 棋谱", sub: "兼容主流连珠与围棋打谱软件", group: "导出", glyph: "export", kbd: "", action: () => app.exportSgfDialog() },
        { title: "导出高清棋谱海报 PNG", sub: "生成 1280×1480 精致木盘分享图", group: "导出", glyph: "image", kbd: "", action: () => app.exportPosterDialog() },
        { title: "查看全部键盘快捷键", sub: "按 Ctrl+/ 随时打开快捷键速查表", group: "帮助", glyph: "keyboard", kbd: "Ctrl+/", action: () => desk.openShortcuts() }
    ]

    readonly property var filtered: {
        const q = query.trim().toLowerCase()
        if (!q) return quickCommands.slice(0, 12)

        const out = []
        for (let i = 0; i < quickCommands.length; i++) {
            const c = quickCommands[i]
            if ((c.title + " " + c.sub + " " + c.group + " " + c.kbd).toLowerCase().includes(q)) {
                out.push(c)
            }
        }
        const ops = app.openingsCatalog || []
        for (let i = 0; i < ops.length; i++) {
            const op = ops[i]
            const hay = (op.code + " " + op.name + " " + op.type + " " + op.note).toLowerCase()
            if (hay.includes(q)) {
                out.push({
                    title: "载入开局：" + op.code + " " + op.name + "局",
                    sub: op.type + " · " + op.note,
                    group: "26 开局",
                    glyph: "board",
                    kbd: op.code,
                    action: () => { desk.nav(0); app.startNewGame(op.code) }
                })
            }
        }
        if (q.length >= 2) {
            const recs = app.quickSearchRecords(query.trim()) || []
            for (let i = 0; i < recs.length; i++) {
                const r = recs[i]
                const rid = r.id
                out.push({
                    title: r.blackName + " vs " + r.whiteName,
                    sub: (r.openingCode ? (r.openingCode + " " + r.openingName + "局 · ") : "") + "共 " + r.moveCount + " 手 · " + r.winReason,
                    group: r.mode === "pro_classic" ? "职业名局" : "本地棋谱",
                    glyph: "library",
                    kbd: "",
                    action: () => { app.loadRecordToArena(rid); desk.nav(0) }
                })
            }
        }
        return out.slice(0, 20)
    }

    function openPalette() {
        query = ""
        selIdx = 0
        searchInput.text = ""
        open()
        searchInput.forceActiveFocus()
    }

    function runSelected() {
        if (selIdx >= 0 && selIdx < filtered.length) {
            const fn = filtered[selIdx].action
            close()
            if (fn) fn()
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: false
            Layout.minimumHeight: 56
            Layout.preferredHeight: 56
            Layout.maximumHeight: 56
            Layout.leftMargin: 18
            Layout.rightMargin: 16
            spacing: 12

            RenjuIcon { name: "search"; size: 20; tone: ink.accent }

            TextInput {
                id: searchInput
                Layout.fillWidth: true
                Layout.fillHeight: true
                verticalAlignment: TextInput.AlignVCenter
                color: ink.title
                font.family: ink.face
                font.pixelSize: 16
                font.weight: Font.Medium
                font.hintingPreference: Font.PreferNoHinting
                renderType: Text.CurveRendering
                selectionColor: ink.action
                selectedTextColor: "#ffffff"
                selectByMouse: true
                onTextChanged: { spotPopup.query = text; spotPopup.selIdx = 0 }
                Keys.onDownPressed: {
                    spotPopup.selIdx = Math.min(spotPopup.filtered.length - 1, spotPopup.selIdx + 1)
                    resList.positionViewAtIndex(spotPopup.selIdx, ListView.Contain)
                }
                Keys.onUpPressed: {
                    spotPopup.selIdx = Math.max(0, spotPopup.selIdx - 1)
                    resList.positionViewAtIndex(spotPopup.selIdx, ListView.Contain)
                }
                Keys.onReturnPressed: spotPopup.runSelected()
                Keys.onEnterPressed: spotPopup.runSelected()
                Keys.onEscapePressed: spotPopup.close()

                OpalText {
                    anchors.verticalCenter: parent.verticalCenter
                    visible: !parent.text
                    text: "搜命令、4 套主题、26 开局，或搜世锦赛职业名局棋手…"
                    color: ink.secondary; size: 15; font.weight: Font.Normal
                }
            }

            Rectangle {
                height: 24; width: 34; radius: 7
                color: ink.wash; border.width: 1; border.color: ink.hair
                OpalText { anchors.centerIn: parent; text: "Esc"; size: 11; color: ink.secondary; font.weight: Font.Medium }
                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: spotPopup.close() }
            }
        }

        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

        ListView {
            id: resList
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: 10
            clip: true
            model: spotPopup.filtered
            spacing: 3
            currentIndex: spotPopup.selIdx
            boundsBehavior: Flickable.DragAndOvershootBounds
            ScrollBar.vertical: OpalScrollBar {}

            delegate: AbstractButton {
                id: resRow
                required property var modelData
                required property int index
                readonly property bool isSel: index === spotPopup.selIdx
                width: ListView.view.width
                height: 44
                hoverEnabled: true
                onHoveredChanged: if (hovered) spotPopup.selIdx = index
                onClicked: { spotPopup.selIdx = index; spotPopup.runSelected() }

                background: Rectangle {
                    radius: 11
                    color: resRow.isSel ? ink.selected : "transparent"
                    border.width: resRow.isSel ? 1 : 0
                    border.color: Qt.alpha(ink.accent, 0.36)
                    Behavior on color { ColorAnimation { duration: 90 } }
                }

                contentItem: RowLayout {
                    anchors { fill: parent; leftMargin: 10; rightMargin: 10 }
                    spacing: 10
                    Rectangle {
                        Layout.preferredWidth: 28; Layout.preferredHeight: 28; radius: 8
                        color: resRow.isSel ? Qt.alpha(ink.accent, ink.dark ? 0.28 : 0.16) : ink.wash
                        RenjuIcon { anchors.centerIn: parent; name: modelData.glyph; size: 15; tone: resRow.isSel ? ink.accent : ink.secondary }
                    }
                    ColumnLayout {
                        Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 1
                        OpalText { text: modelData.title; size: 13.5; font.weight: resRow.isSel ? Font.DemiBold : Font.Medium; Layout.fillWidth: true }
                        OpalText { visible: !!modelData.sub; text: modelData.sub; size: 11; color: ink.secondary; Layout.fillWidth: true }
                    }
                    Rectangle {
                        Layout.preferredHeight: 22; Layout.preferredWidth: Math.ceil(grpLbl.implicitWidth) + 14; radius: 7; clip: true
                        color: ink.wash; border.width: 1; border.color: ink.hair
                        OpalText { id: grpLbl; anchors.centerIn: parent; text: modelData.kbd || modelData.group; size: 10.5; color: ink.secondary; font.weight: Font.Medium }
                    }
                    OpalText {
                        visible: resRow.isSel
                        text: "↵"; size: 13; color: ink.accent; font.weight: Font.DemiBold
                    }
                }
            }
        }

        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: false
            Layout.minimumHeight: 36
            Layout.preferredHeight: 36
            Layout.maximumHeight: 36
            Layout.leftMargin: 16
            Layout.rightMargin: 16
            OpalText {
                Layout.fillWidth: true
                text: "共 " + spotPopup.filtered.length + " 项 · 支持主题热切换 / 26 开局 / 300 职业名局快搜"
                size: 11.5; color: ink.secondary
            }
            OpalText { text: "↑↓ 切换   Enter 执行   Esc 关闭"; size: 11.5; color: ink.secondary }
        }
    }
}
