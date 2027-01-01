import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "opal"

Flickable {
    id: acadPage
    property string filterType: "all" // all | 直止 | 斜止 | balanced
    contentHeight: mainCol.implicitHeight + 28
    clip: true
    boundsBehavior: Flickable.DragAndOvershootBounds
    ScrollBar.vertical: OpalScrollBar {}

    readonly property var filteredOpenings: {
        const all = app.openingsCatalog || []
        if (filterType === "all") return all
        if (filterType === "balanced") return all.filter(o => o.tendency === "balanced" || o.tendency === "white")
        return all.filter(o => o.type === filterType)
    }

    ColumnLayout {
        id: mainCol
        width: acadPage.width - 32
        x: 16; y: 6
        spacing: 14

        // RIF Forbidden Rules Interactive Lab
        OpalCard {
            Layout.fillWidth: true
            implicitHeight: forbCol.implicitHeight + 28
            curve: 16
            ColumnLayout {
                id: forbCol
                anchors { fill: parent; margins: 16 }
                spacing: 12
                ColumnLayout {
                    Layout.fillWidth: true; spacing: 3
                    OpalText { Layout.fillWidth: true; Layout.minimumWidth: 0; text: "国际连珠联盟 (RIF) 核心禁手交互实验室"; size: 15.5; font.weight: Font.DemiBold }
                    OpalText {
                        Layout.fillWidth: true; Layout.minimumWidth: 0; wrapMode: Text.Wrap; size: 12; color: ink.secondary
                        text: "连珠规则对先行黑棋设有三三、四四、长连三大禁手（白棋无禁手，长连亦算获胜）。点击下方任意经典案例载入棋盘，将鼠标悬停于红叉禁点上即可体验「禁手棋筋透视连线」："
                    }
                }

                GridLayout {
                    Layout.fillWidth: true
                    columns: acadPage.width >= 1060 ? 4 : 2
                    columnSpacing: 10; rowSpacing: 10
                    Repeater {
                        model: [
                            { key: "double3", title: "1. 三三禁手", col: ink.bad, desc: "黑棋一子同时形成两个或以上真活三（含跳活三），判黑禁手负。" },
                            { key: "double4", title: "2. 单线四四禁手", col: ink.bad, desc: "黑棋一子同时形成两个及以上独立冲四/活四（含单线 B_BBB_B 双冲四）。" },
                            { key: "overline_five", title: "3. 长连 vs 五连优先", col: ink.warn, desc: "黑棋 6 子及以上为长连禁手；但若落子同时成精确 5 连，五连优先判黑胜！" },
                            { key: "false3", title: "4. RIF 9.3 以禁解禁", col: ink.good, desc: "看似双活三，但其中一个三成活四必经点本身是四四禁点，故该三为假活三，黑可合法落子！" }
                        ]
                        delegate: OpalCard {
                            required property var modelData
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            Layout.minimumWidth: 0
                            Layout.fillHeight: true
                            implicitHeight: Math.max(152, fCardCol.implicitHeight + 24)
                            curve: 12; color: ink.wash
                            ColumnLayout {
                                id: fCardCol
                                anchors { fill: parent; margins: 12 }
                                spacing: 7
                                OpalText { Layout.fillWidth: true; Layout.minimumWidth: 0; text: modelData.title; size: 13; font.weight: Font.DemiBold; color: modelData.col }
                                OpalText { Layout.fillWidth: true; Layout.minimumWidth: 0; Layout.fillHeight: true; wrapMode: Text.Wrap; size: 11.5; color: ink.secondary; text: modelData.desc }
                                OpalButton {
                                    Layout.fillWidth: true; text: "载入棋盘实测"; size: 12; implicitHeight: 30
                                    onClicked: { app.loadForbiddenDemo(modelData.key); desk.nav(0) }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 26 Official RIF Openings Encyclopedia
        OpalCard {
            Layout.fillWidth: true
            implicitHeight: catCol.implicitHeight + 28
            curve: 16
            ColumnLayout {
                id: catCol
                anchors { fill: parent; margins: 16 }
                spacing: 12

                GridLayout {
                    z: 10
                    Layout.fillWidth: true
                    columns: acadPage.width >= 860 ? 2 : 1
                    columnSpacing: 12; rowSpacing: 8
                    ColumnLayout {
                        Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 3
                        OpalText { Layout.fillWidth: true; Layout.minimumWidth: 0; text: "国际连珠法定 26 种开局图鉴 (直止 13 局 + 斜止 13 局)"; size: 15.5; font.weight: Font.DemiBold }
                        OpalText {
                            Layout.fillWidth: true; Layout.minimumWidth: 0; wrapMode: Text.Wrap; size: 11.5; color: ink.secondary
                            text: "《彭氏口诀》：“寒星溪月疏星首，花残二月并白莲，雨月金星追黑玉，松丘新宵瑞山腥；星月长峡恒水流，白莲垂俏云浦岚，黑玉银月倚明星，斜月名月堪称朋。”"
                        }
                    }
                    OpalTabs {
                        Layout.preferredWidth: Math.min(332, Math.max(260, acadPage.width - 64))
                        Layout.alignment: acadPage.width >= 860 ? Qt.AlignRight | Qt.AlignVCenter : Qt.AlignLeft
                        labels: ["全部 26", "直止 13", "斜止 13", "均衡/白优"]
                        current: ({ all: 0, "直止": 1, "斜止": 2, balanced: 3 })[acadPage.filterType] || 0
                        onChosen: function(i) { acadPage.filterType = ["all", "直止", "斜止", "balanced"][i] }
                    }
                }

                GridLayout {
                    Layout.fillWidth: true
                    columns: Math.max(2, Math.floor((acadPage.width - 64) / 225))
                    columnSpacing: 10; rowSpacing: 10

                    Repeater {
                        model: acadPage.filteredOpenings
                        delegate: OpalCard {
                            required property var modelData
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            Layout.minimumWidth: 0
                            implicitHeight: Math.max(122, openCardCol.implicitHeight + 20)
                            curve: 12
                            color: ink.wash

                            ColumnLayout {
                                id: openCardCol
                                anchors { fill: parent; margins: 10 }
                                spacing: 8
                                RowLayout {
                                    Layout.fillWidth: true; spacing: 10
                                    // Crisp 5x5 miniature opening preview with rounded frame
                                    Rectangle {
                                        width: 58; height: 58; radius: 8; clip: true
                                        color: "#d9ac52"
                                        border.width: 1; border.color: Qt.alpha("#4b3110", 0.35)
                                        Canvas {
                                            anchors.fill: parent
                                            property int w2x: modelData.w2x
                                            property int w2y: modelData.w2y
                                            property int b3x: modelData.b3x
                                            property int b3y: modelData.b3y
                                            onPaint: {
                                                const ctx = getContext("2d")
                                                ctx.clearRect(0, 0, 58, 58)
                                                ctx.strokeStyle = "#4b3110"; ctx.lineWidth = 0.8
                                                for (let i = 0; i < 5; i++) {
                                                    const p = 9 + i * 10
                                                    ctx.beginPath(); ctx.moveTo(9, p); ctx.lineTo(49, p); ctx.stroke()
                                                    ctx.beginPath(); ctx.moveTo(p, 9); ctx.lineTo(p, 49); ctx.stroke()
                                                }
                                                function drawDot(gx, gy, col, num, txtCol) {
                                                    const cx = 29 + gx * 10, cy = 29 - gy * 10
                                                    ctx.fillStyle = col
                                                    ctx.beginPath(); ctx.arc(cx, cy, 4.4, 0, Math.PI * 2); ctx.fill()
                                                    ctx.fillStyle = txtCol
                                                    ctx.font = "bold 6.5px '" + ink.face + "', sans-serif"
                                                    ctx.textAlign = "center"; ctx.textBaseline = "middle"
                                                    ctx.fillText(num, cx, cy + 0.4)
                                                }
                                                drawDot(0, 0, "#14161d", "1", "#ffffff")
                                                drawDot(w2x, w2y, "#ffffff", "2", "#14161d")
                                                drawDot(b3x, b3y, "#14161d", "3", "#fbbf24")
                                            }
                                        }
                                    }
                                    ColumnLayout {
                                        Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 2
                                        OpalText { Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight; text: modelData.code + " " + modelData.name + "局"; size: 13.5; font.weight: Font.DemiBold }
                                        OpalText { Layout.fillWidth: true; Layout.minimumWidth: 0; text: modelData.type + "打法"; size: 11; color: ink.link; font.weight: Font.Medium }
                                        OpalText { Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight; text: modelData.note; size: 11; color: ink.secondary }
                                    }
                                }
                                OpalButton {
                                    Layout.fillWidth: true; text: "载入此开局实战"; size: 11.5; implicitHeight: 28
                                    onClicked: { desk.nav(0); app.startNewGame(modelData.code) }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
