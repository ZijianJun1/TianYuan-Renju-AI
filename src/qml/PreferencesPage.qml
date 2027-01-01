import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "opal"

// HoshiToolbox-Standard Full-Page macOS System Preferences with 4-Theme Visual Gallery
RowLayout {
    id: prefsPage
    readonly property var titles: ["外观与主题", "棋盘与声学", "引擎与算力", "关于天元"]
    readonly property var glyphs: ["palette", "sound", "cpu", "info"]
    spacing: 16

    // Left Category Sidebar
    ColumnLayout {
        Layout.alignment: Qt.AlignTop
        Layout.leftMargin: 12
        Layout.topMargin: 10
        spacing: 4
        Repeater {
            model: prefsPage.titles
            delegate: OpalButton {
                required property string modelData
                required property int index
                objectName: "opalPref" + index
                glyph: prefsPage.glyphs[index]
                Layout.preferredWidth: desk.compact ? 124 : 162
                implicitHeight: 36
                curve: 11
                size: 13.5
                text: modelData
                active: desk.preferencePane === index
                aligned: true
                quiet: true
                onClicked: desk.preferencePane = index
            }
        }
    }

    Rectangle { width: 1; Layout.fillHeight: true; color: ink.hair }

    // Right Scrollable Pane
    Flickable {
        id: content
        Layout.fillWidth: true
        Layout.fillHeight: true
        clip: true
        boundsBehavior: Flickable.DragAndOvershootBounds
        contentHeight: column.implicitHeight + 52
        ScrollBar.vertical: OpalScrollBar {}

        Connections {
            target: desk
            function onPreferencePaneChanged() {
                content.contentY = 0
                if (!ink.reduced) paneFade.restart()
            }
        }
        NumberAnimation {
            id: paneFade
            target: column; property: "opacity"
            from: 0.55; to: 1.0
            duration: ink.duration(170)
            easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier
        }

        ColumnLayout {
            id: column
            width: Math.min(760, parent.width - 40)
            anchors.horizontalCenter: parent.horizontalCenter
            y: 16
            spacing: 20

            OpalText {
                text: prefsPage.titles[desk.preferencePane] || "设置"
                size: 24
                font.weight: Font.DemiBold
            }

            // =================================================================
            // PANE 0: APPEARANCE & 4-THEME VISUAL GALLERY
            // =================================================================
            ColumnLayout {
                visible: desk.preferencePane === 0
                Layout.fillWidth: true
                spacing: 16

                ColumnLayout {
                    Layout.fillWidth: true; spacing: 4
                    OpalText { text: "天元旗舰场景 · 星愿 Opal 2.5 液态玻璃同步生效"; font.weight: Font.DemiBold; size: 15 }
                    OpalText {
                        Layout.fillWidth: true; size: 12; color: ink.secondary; wrapMode: Text.Wrap
                        text: "四套场景主题全面接入 macOS Tahoe 液态玻璃、顶部灵动岛、PingFang SC 几何字体与动态背景，零重启热切换不断局。"
                    }
                }

                GridLayout {
                    Layout.fillWidth: true
                    columns: column.width >= 540 ? 2 : 1
                    rowSpacing: 12; columnSpacing: 12

                    Repeater {
                        model: [
                            {
                                id: "opal",
                                name: "欧泊 · 极简苹果",
                                sub: "macOS Tahoe 液态玻璃 · 澄澈通透",
                                defaultAccent: "blue",
                                skyTop: "#edf4ff", skyMid: "#f7f8fc", skyBot: "#e9efff",
                                miniCard: "#ffffff", miniRail: "#e6edf8", miniAccent: "#007aff",
                                miniBoard: "#dfb25c", darkPreview: false, glyph: "sparkles"
                            },
                            {
                                id: "starsea",
                                name: "星海 · 原生",
                                sub: "深邃星穹极光 · 闪烁星辰玻璃",
                                defaultAccent: "blue",
                                skyTop: "#080f22", skyMid: "#112040", skyBot: "#0b1428",
                                miniCard: "#18284a", miniRail: "#13213e", miniAccent: "#4ea8ff",
                                miniBoard: "#7a5335", darkPreview: true, glyph: "moon"
                            },
                            {
                                id: "sakura",
                                name: "晴空樱花",
                                sub: "京都春晴飘樱 · 柔粉奶霜透光",
                                defaultAccent: "rose",
                                skyTop: "#e8f3ff", skyMid: "#fff4f8", skyBot: "#ffe6f0",
                                miniCard: "#ffffff", miniRail: "#ffeaf2", miniAccent: "#e12d6a",
                                miniBoard: "#e4be73", darkPreview: false, glyph: "sun"
                            },
                            {
                                id: "monochrome",
                                name: "素简 · 昼夜",
                                sub: "画廊黑白极简 · 随昼夜自动换幕",
                                defaultAccent: "graphite",
                                skyTop: "#f5f5f7", skyMid: "#ebebf0", skyBot: "#141418",
                                miniCard: "#ffffff", miniRail: "#e4e4e9", miniAccent: "#2d3038",
                                miniBoard: "#2d303b", darkPreview: false, glyph: "board"
                            }
                        ]
                        delegate: AbstractButton {
                            id: themeCard
                            required property var modelData
                            readonly property bool chosen: ink.sceneTheme === modelData.id
                            objectName: "opalThemeCard_" + modelData.id
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            implicitHeight: 156
                            padding: 0
                            hoverEnabled: true
                            Accessible.name: modelData.name
                            onClicked: {
                                app.setOption("sceneTheme", modelData.id)
                                app.setOption("mode", "auto")
                                app.setOption("accent", modelData.defaultAccent)
                                desk.showNotice("已热切换至「" + modelData.name + "」（当前对局与模型持续保留）", "good")
                            }
                            scale: themeCard.down && !ink.reduced ? 0.985 : 1.0
                            Behavior on scale { enabled: !ink.reduced; NumberAnimation { duration: ink.duration(120); easing.type: Easing.OutCubic } }

                            background: Rectangle {
                                radius: 16
                                color: ink.card
                                border.width: themeCard.chosen ? 2 : 1
                                border.color: themeCard.chosen ? ink.accent : themeCard.hovered ? ink.border : ink.hair
                                Behavior on border.color { ColorAnimation { duration: 140 } }
                            }

                            contentItem: Item {
                                ColumnLayout {
                                    anchors.fill: parent
                                    anchors.margins: 8
                                    spacing: 8

                                    Rectangle {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: 88
                                        radius: 11
                                        clip: true
                                        gradient: Gradient {
                                            GradientStop { position: 0.0; color: themeCard.modelData.skyTop }
                                            GradientStop { position: 0.55; color: themeCard.modelData.skyMid }
                                            GradientStop { position: 1.0; color: themeCard.modelData.skyBot }
                                        }
                                        border.width: 1
                                        border.color: themeCard.modelData.darkPreview ? "#28ffffff" : "#18000000"

                                        Rectangle {
                                            x: 12; y: 12; width: 150; height: 64; radius: 8
                                            color: themeCard.modelData.miniCard
                                            opacity: 0.94
                                            border.width: 1
                                            border.color: themeCard.modelData.darkPreview ? "#30ffffff" : "#18000000"
                                            Rectangle {
                                                x: 4; y: 4; width: 32; height: 56; radius: 5
                                                color: themeCard.modelData.miniRail
                                                Row {
                                                    x: 5; y: 5; spacing: 2.5
                                                    Rectangle { width: 4; height: 4; radius: 2; color: "#ff5f57" }
                                                    Rectangle { width: 4; height: 4; radius: 2; color: "#febc2e" }
                                                    Rectangle { width: 4; height: 4; radius: 2; color: "#28c840" }
                                                }
                                                Rectangle { x: 5; y: 16; width: 22; height: 5; radius: 2.5; color: themeCard.modelData.miniAccent; opacity: 0.88 }
                                                Rectangle { x: 5; y: 24; width: 18; height: 4; radius: 2; color: themeCard.modelData.darkPreview ? "#34ffffff" : "#18000000" }
                                                Rectangle { x: 5; y: 31; width: 20; height: 4; radius: 2; color: themeCard.modelData.darkPreview ? "#24ffffff" : "#12000000" }
                                            }
                                            Rectangle {
                                                x: 44; y: 8; width: 48; height: 48; radius: 5
                                                color: themeCard.modelData.miniBoard
                                                border.width: 0.8; border.color: "#44000000"
                                                Rectangle { x: 20; y: 20; width: 8; height: 8; radius: 4; color: "#15171e" }
                                                Rectangle { x: 20; y: 11; width: 8; height: 8; radius: 4; color: "#ffffff"; border.width: 0.5; border.color: "#44000000" }
                                                Rectangle { x: 29; y: 11; width: 8; height: 8; radius: 4; color: "#15171e"; border.width: 1; border.color: "#fbbf24" }
                                            }
                                            Rectangle { x: 98; y: 8;  width: 44; height: 12; radius: 3.5; color: Qt.alpha(themeCard.modelData.miniAccent, 0.24) }
                                            Rectangle { x: 98; y: 24; width: 44; height: 14; radius: 3.5; color: themeCard.modelData.darkPreview ? "#22ffffff" : "#10000000" }
                                            Rectangle { x: 98; y: 42; width: 44; height: 14; radius: 3.5; color: themeCard.modelData.darkPreview ? "#18ffffff" : "#0b000000" }
                                        }

                                        Rectangle {
                                            anchors.right: parent.right; anchors.rightMargin: 18; anchors.verticalCenter: parent.verticalCenter
                                            width: 52; height: 52; radius: 26
                                            color: Qt.alpha(themeCard.modelData.miniAccent, themeCard.modelData.darkPreview ? 0.28 : 0.16)
                                            border.width: 1; border.color: Qt.alpha(themeCard.modelData.miniAccent, 0.45)
                                            RenjuIcon { anchors.centerIn: parent; name: themeCard.modelData.glyph; size: 24; tone: themeCard.modelData.miniAccent }
                                        }

                                        Rectangle {
                                            visible: themeCard.chosen
                                            anchors.top: parent.top; anchors.right: parent.right; anchors.margins: 7
                                            height: 20; radius: 10
                                            width: activeLbl.implicitWidth + 14
                                            color: ink.action
                                            OpalText {
                                                id: activeLbl; anchors.centerIn: parent
                                                text: "正在使用"; size: 10; font.weight: Font.DemiBold; color: "#ffffff"
                                            }
                                        }
                                    }

                                    RowLayout {
                                        Layout.fillWidth: true
                                        Layout.leftMargin: 4; Layout.rightMargin: 4
                                        spacing: 9
                                        Rectangle {
                                            Layout.preferredWidth: 32; Layout.preferredHeight: 32; radius: 9
                                            color: Qt.alpha(themeCard.modelData.miniAccent, ink.dark ? 0.22 : 0.13)
                                            RenjuIcon { anchors.centerIn: parent; name: themeCard.modelData.glyph; size: 17; tone: themeCard.modelData.miniAccent }
                                        }
                                        ColumnLayout {
                                            Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 1
                                            OpalText {
                                                Layout.fillWidth: true; Layout.minimumWidth: 0
                                                text: themeCard.modelData.name
                                                size: 13.5; font.weight: Font.DemiBold
                                                color: themeCard.chosen ? ink.link : ink.title
                                            }
                                            OpalText {
                                                Layout.fillWidth: true; Layout.minimumWidth: 0
                                                text: themeCard.modelData.sub
                                                size: 11; color: ink.secondary
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                OpalText { text: "明暗模式"; size: 13; color: ink.secondary; font.weight: Font.DemiBold }
                RowLayout {
                    spacing: 8
                    Repeater {
                        model: ["auto", "light", "dark"]
                        delegate: OpalButton {
                            required property string modelData
                            required property int index
                            objectName: "opalMode" + index
                            active: app.options.mode === modelData
                            text: ["自动 / 跟随主题", "浅色", "深色"][index]
                            onClicked: app.setOption("mode", modelData)
                        }
                    }
                }

                OpalText { text: "强调色"; size: 13; color: ink.secondary; font.weight: Font.DemiBold }
                Flow {
                    Layout.fillWidth: true
                    spacing: 8
                    Repeater {
                        model: [
                            { id: "blue",     name: "海蓝", swatch: "#007aff" },
                            { id: "indigo",   name: "靛紫", swatch: "#5856d6" },
                            { id: "amber",    name: "榧金", swatch: "#e08e00" },
                            { id: "teal",     name: "青绿", swatch: "#00897b" },
                            { id: "rose",     name: "玫瑰", swatch: "#d62d6c" },
                            { id: "graphite", name: "墨韵", swatch: "#484b56" }
                        ]
                        delegate: AbstractButton {
                            id: swPill
                            required property var modelData
                            readonly property bool chosen: app.options.accent === modelData.id
                            implicitHeight: 34
                            implicitWidth: swRow.implicitWidth + 24
                            hoverEnabled: true
                            onClicked: app.setOption("accent", modelData.id)
                            scale: down && !ink.reduced ? 0.97 : 1.0
                            Behavior on scale { enabled: !ink.reduced; NumberAnimation { duration: 100; easing.type: Easing.OutCubic } }
                            background: Rectangle {
                                radius: 17
                                color: swPill.chosen ? ink.selected : (swPill.hovered ? ink.hover : ink.card)
                                border.width: swPill.chosen ? 1.5 : 1
                                border.color: swPill.chosen ? ink.accent : ink.hair
                                Behavior on color { ColorAnimation { duration: 110 } }
                            }
                            contentItem: Row {
                                id: swRow
                                anchors.centerIn: parent
                                spacing: 7
                                Rectangle {
                                    anchors.verticalCenter: parent.verticalCenter
                                    width: 10; height: 10; radius: 5; color: swPill.modelData.swatch
                                }
                                OpalText {
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: swPill.modelData.name
                                    size: 13
                                    color: swPill.chosen ? ink.link : ink.title
                                    font.weight: swPill.chosen ? Font.DemiBold : Font.Medium
                                }
                            }
                        }
                    }
                }

                OpalCard {
                    Layout.fillWidth: true
                    implicitHeight: accCol.implicitHeight
                    curve: 16
                    ColumnLayout {
                        id: accCol
                        anchors.fill: parent
                        spacing: 0

                        RowLayout {
                            Layout.fillWidth: true
                            Layout.margins: 14
                            spacing: 12
                            ColumnLayout {
                                Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 2
                                OpalText { Layout.fillWidth: true; text: "减少动态效果"; size: 14; font.weight: Font.Medium }
                                OpalText { Layout.fillWidth: true; text: "关闭弹簧回弹、星辰闪烁与飘樱动画"; size: 12; color: ink.secondary }
                            }
                            OpalToggle { checked: !!app.options.reduce; onClicked: app.setOption("reduce", !app.options.reduce) }
                        }

                        Rectangle { Layout.fillWidth: true; Layout.leftMargin: 14; Layout.rightMargin: 14; height: 1; color: ink.hair }

                        RowLayout {
                            Layout.fillWidth: true
                            Layout.margins: 14
                            spacing: 12
                            ColumnLayout {
                                Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 2
                                OpalText { Layout.fillWidth: true; text: "降低透明度"; size: 14; font.weight: Font.Medium }
                                OpalText { Layout.fillWidth: true; text: "使用实色磨砂底板替代液态玻璃折射（高对比度）"; size: 12; color: ink.secondary }
                            }
                            OpalToggle { checked: !!app.options.opaque; onClicked: app.setOption("opaque", !app.options.opaque) }
                        }
                    }
                }
            }

            // =================================================================
            // PANE 1: BOARD MATERIAL, ACOUSTICS & TOURNAMENT RULES
            // =================================================================
            ColumnLayout {
                visible: desk.preferencePane === 1
                Layout.fillWidth: true
                spacing: 14

                OpalCard {
                    Layout.fillWidth: true
                    implicitHeight: matCol.implicitHeight + 28
                    curve: 16
                    ColumnLayout {
                        id: matCol
                        anchors { fill: parent; margins: 14 }
                        spacing: 12
                        OpalText { text: "棋盘材质与辅助视图"; size: 13; font.weight: Font.DemiBold; color: ink.secondary }

                        RowLayout {
                            Layout.fillWidth: true
                            OpalText { text: "棋盘木石材质"; Layout.fillWidth: true }
                            OpalChoice {
                                Layout.preferredWidth: 210
                                currentVal: app.options.boardTheme
                                choices: [
                                    { id: "kaya", name: "本榧金木 (经典)" },
                                    { id: "walnut", name: "胡桃深木 (书房)" },
                                    { id: "jade", name: "青瓷玉石 (素雅)" },
                                    { id: "graphite", name: "欧泊石墨 (极简)" }
                                ]
                                onChosen: function(v) { app.setOption("boardTheme", v) }
                            }
                        }

                        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

                        RowLayout {
                            Layout.fillWidth: true
                            OpalText { text: "显示棋子手数序号"; Layout.fillWidth: true }
                            OpalToggle { checked: !!app.options.showMoveNums; onClicked: app.setOption("showMoveNums", !app.options.showMoveNums) }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            OpalText { text: "实时标示黑棋禁手点（含棋筋透视）"; Layout.fillWidth: true }
                            OpalToggle { checked: !!app.options.showForbidden; onClicked: app.setOption("showForbidden", !app.options.showForbidden) }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            OpalText { text: "显示 AI 候选手热力图与 PV 变化预览"; Layout.fillWidth: true }
                            OpalToggle { checked: !!app.options.showHeatmap; onClicked: app.setOption("showHeatmap", !app.options.showHeatmap) }
                        }
                    }
                }

                OpalCard {
                    Layout.fillWidth: true
                    implicitHeight: audCol.implicitHeight + 28
                    curve: 16
                    ColumnLayout {
                        id: audCol
                        anchors { fill: parent; margins: 14 }
                        spacing: 12
                        OpalText { text: "物理建模声学与赛事规则"; size: 13; font.weight: Font.DemiBold; color: ink.secondary }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            OpalText { text: "木石落子拟真音效 (原生低延迟混音)"; Layout.fillWidth: true }
                            OpalButton {
                                text: "试听音效"; size: 12; implicitHeight: 28
                                onClicked: app.testAudioFx()
                            }
                            OpalToggle { checked: !!app.options.soundEnabled; onClicked: app.setOption("soundEnabled", !app.options.soundEnabled) }
                        }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 12
                            OpalText { text: "音效音量"; Layout.preferredWidth: 84 }
                            OpalSlider {
                                Layout.fillWidth: true; from: 0.0; to: 1.0; stepSize: 0.05
                                value: app.options.soundVolume
                                onMoved: app.setOption("soundVolume", value)
                            }
                            OpalText { text: Math.round(app.options.soundVolume * 100) + "%"; mono: true; size: 12.5; color: ink.secondary; Layout.preferredWidth: 42 }
                        }

                        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

                        RowLayout {
                            Layout.fillWidth: true
                            OpalText { text: "黑棋禁手裁决"; Layout.fillWidth: true }
                            OpalChoice {
                                Layout.preferredWidth: 210
                                currentVal: app.options.forbiddenEnforce
                                choices: [
                                    { id: "block", name: "防误触拦截提示" },
                                    { id: "lose",  name: "大赛严格判负 (抓禁)" }
                                ]
                                onChosen: function(v) { app.setOption("forbiddenEnforce", v) }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            OpalText { text: "赛会每方时限 (人机/双人通用)"; Layout.fillWidth: true }
                            OpalChoice {
                                Layout.preferredWidth: 210
                                currentVal: app.options.clockMinutes
                                choices: [
                                    { id: 0,  name: "无限时自由推演" },
                                    { id: 5,  name: "5 分钟快棋" },
                                    { id: 10, name: "10 分钟包干" },
                                    { id: 15, name: "15 分钟锦标赛" },
                                    { id: 30, name: "30 分钟慢棋" }
                                ]
                                onChosen: function(v) { app.setOption("clockMinutes", Number(v)) }
                            }
                        }
                    }
                }
            }

            // =================================================================
            // PANE 2: ENGINE & RTX GPU COMPUTE (CLEAN, NO EVOLUTION CLUTTER)
            // =================================================================
            ColumnLayout {
                visible: desk.preferencePane === 2
                Layout.fillWidth: true
                spacing: 14

                OpalCard {
                    Layout.fillWidth: true
                    implicitHeight: engCol.implicitHeight + 28
                    curve: 16
                    ColumnLayout {
                        id: engCol
                        anchors { fill: parent; margins: 14 }
                        spacing: 14
                        OpalText { text: "AlphaRenju 6.5 GPU × C++20 引擎算力配置"; size: 13; font.weight: Font.DemiBold; color: ink.secondary }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 12
                            ColumnLayout {
                                Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 2
                                OpalText { Layout.fillWidth: true; text: "AI 思考时长偏好 (动态钟控)" }
                                OpalText { Layout.fillWidth: true; text: "时间充裕且局面复杂时自动深算延考，读秒阶段自动收紧绝不超时"; size: 11.5; color: ink.secondary; wrapMode: Text.Wrap }
                            }
                            OpalTabs {
                                Layout.preferredWidth: 246
                                labels: ["快捷", "标准", "深度长考"]
                                current: ({ quick: 0, fast: 0, standard: 1, deep: 2 })[app.options.thinkPace] !== undefined
                                         ? ({ quick: 0, fast: 0, standard: 1, deep: 2 })[app.options.thinkPace] : 1
                                onChosen: function(i) { app.setOption("thinkPace", ["quick", "standard", "deep"][i]) }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 10
                            ColumnLayout {
                                Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 2
                                OpalText { Layout.fillWidth: true; text: "最快落子间隔下限 (防瞬落，可手动输入)" }
                                OpalText { Layout.fillWidth: true; text: "仅约束开局书命中或秒算时的最短间隔 (0~60000ms)；深算超此值时算完即落"; size: 11.5; color: ink.secondary; wrapMode: Text.Wrap }
                            }
                            OpalSlider {
                                Layout.preferredWidth: 116; from: 0; to: 3000; stepSize: 50
                                value: Math.min(3000, Number(app.options.minMoveIntervalMs || 350))
                                onMoved: app.setOption("minMoveIntervalMs", Math.round(value))
                            }
                            OpalField {
                                Layout.preferredWidth: 80; Layout.preferredHeight: 32
                                horizontalAlignment: TextInput.AlignRight
                                font.pixelSize: 13
                                font.features: ({ "tnum": 1 })
                                validator: IntValidator { bottom: 0; top: 60000 }
                                text: String(app.options.minMoveIntervalMs !== undefined ? app.options.minMoveIntervalMs : 350)
                                onEditingFinished: {
                                    const v = parseInt(text)
                                    if (!isNaN(v)) app.setOption("minMoveIntervalMs", Math.max(0, Math.min(60000, v)))
                                    else text = String(app.options.minMoveIntervalMs !== undefined ? app.options.minMoveIntervalMs : 350)
                                }
                            }
                            OpalText { text: "ms"; mono: true; size: 12; color: ink.secondary }
                        }

                        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 12
                            ColumnLayout {
                                Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 2
                                OpalText { Layout.fillWidth: true; text: "AI 算力加速后端（DirectML 全显卡 / CUDA / CPU）" }
                                OpalText {
                                    Layout.fillWidth: true
                                    text: app.gpuState.available
                                          ? ("已检测到 " + app.gpuState.name + " (" + app.gpuState.precision + ")，运行 AlphaRenju 7.0 Apex 29.1M 双规则专精网络")
                                          : "未检测到硬件加速显卡，当前自动运行纯 CPU 引擎 (ApexNNUE 7.0)"
                                    size: 11.5; color: ink.secondary; wrapMode: Text.Wrap
                                }
                            }
                            OpalTabs {
                                Layout.preferredWidth: 246
                                labels: ["自动 GPU", "强制 GPU", "纯 CPU"]
                                current: ({ auto: 0, gpu: 1, cpu: 2 })[app.options.computeBackend] !== undefined
                                         ? ({ auto: 0, gpu: 1, cpu: 2 })[app.options.computeBackend] : 0
                                onChosen: function(i) { app.setOption("computeBackend", ["auto", "gpu", "cpu"][i]) }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true; spacing: 12
                            ColumnLayout {
                                Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 2
                                OpalText { Layout.fillWidth: true; text: "AI 主动棋风偏好 (先手权与追杀度)" }
                                OpalText { Layout.fillWidth: true; text: "锐利强攻优先抢占先手、触发 24 层 df-pn 连杀追击，杜绝消极单防"; size: 11.5; color: ink.secondary; wrapMode: Text.Wrap }
                            }
                            OpalTabs {
                                Layout.preferredWidth: 246
                                labels: ["锐利强攻", "均衡大师", "沉稳控盘"]
                                current: ({ sharp: 0, balanced: 1, solid: 2 })[app.options.playStyle] !== undefined
                                         ? ({ sharp: 0, balanced: 1, solid: 2 })[app.options.playStyle] : 0
                                onChosen: function(i) { app.setOption("playStyle", ["sharp", "balanced", "solid"][i]) }
                            }
                        }
                    }
                }
            }

            // =================================================================
            // PANE 3: ABOUT TIANYUAN & ENGINE SPECS
            // =================================================================
            ColumnLayout {
                visible: desk.preferencePane === 3
                Layout.fillWidth: true
                spacing: 14

                OpalCard {
                    Layout.fillWidth: true
                    implicitHeight: aboutCol.implicitHeight + 32
                    curve: 18
                    ColumnLayout {
                        id: aboutCol
                        anchors { fill: parent; margins: 18 }
                        spacing: 14

                        RowLayout {
                            Layout.fillWidth: true; spacing: 14
                            Rectangle {
                                width: 54; height: 54; radius: 15
                                gradient: Gradient {
                                    GradientStop { position: 0.0; color: "#f6b84b" }
                                    GradientStop { position: 1.0; color: "#c97a00" }
                                }
                                border.width: 1; border.color: "#55ffffff"
                                OpalText { anchors.centerIn: parent; text: "天"; size: 26; font.weight: Font.Bold; color: "#141008" }
                            }
                            ColumnLayout {
                                Layout.fillWidth: true; spacing: 3
                                OpalText { text: "天元 · 国际连珠 AI"; size: 20; font.weight: Font.DemiBold }
                                OpalText { text: "Opal 2.5 Tahoe 前端架构 · AlphaRenju 7.0 Apex × ApexNNUE-v7 双核引擎"; size: 12.5; color: ink.secondary }
                            }
                        }

                        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

                        GridLayout {
                            Layout.fillWidth: true
                            columns: 2
                            columnSpacing: 16; rowSpacing: 10
                            Repeater {
                                model: [
                                    { k: "旗舰主网络", v: "29.1M StarDome-v7 Apex (14×320 · 四向9格对角 + 2×全盘自注意力)" },
                                    { k: "双规则专精", v: "RIF 禁手专精 + 自由无禁手纯先手对称 (0.000000 误差)" },
                                    { k: "原生态搜索", v: "C++20 批量 DAG-MCTS · 8重对称缓存 · 对手回合后台沉思" },
                                    { k: "战术杀棋核", v: "C++20 40层 df-pn VCT + 树内 VCF 探针 + 深度 DOE 开局书" },
                                    { k: "纯 CPU 引擎", v: "ApexNNUE-v7 四向增量线型网络 (88K 参数 · 3.6× 提速)" },
                                    { k: "内置名局库", v: "300 局世锦赛 / 名人战 / 全国赛巅峰棋谱" }
                                ]
                                delegate: ColumnLayout {
                                    Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 2
                                    OpalText { text: modelData.k; size: 11.5; color: ink.secondary }
                                    OpalText { text: modelData.v; size: 12.5; font.weight: Font.Medium; Layout.fillWidth: true }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
