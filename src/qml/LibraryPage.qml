import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "opal"

Item {
    id: libPage
    property string searchQ: ""
    property bool starOnly: false
    property string catFilter: "all" // "all" | "pro" | "mine"
    property var ctxRecord: null
    property var pendingDeleteRec: null
    readonly property int curMoves: app.arenaInfo ? (app.arenaInfo.moveCount || 0) : 0
    readonly property bool compactLib: width < 960

    function askDelete(rec) {
        if (!rec) return
        pendingDeleteRec = rec
        delConfirmSheet.open()
    }

    OpalSheet {
        id: delConfirmSheet
        width: Math.min(390, libPage.width - 48)
        implicitHeight: delCol.implicitHeight + 40
        ColumnLayout {
            id: delCol
            anchors { fill: parent; margins: 20 }
            spacing: 14
            OpalText { text: "确认删除此棋谱？"; size: 17; font.weight: Font.DemiBold }
            OpalText {
                Layout.fillWidth: true; wrapMode: Text.Wrap; size: 13; color: ink.secondary
                text: libPage.pendingDeleteRec
                      ? ("即将永久删除「" + libPage.pendingDeleteRec.blackName + " vs " + libPage.pendingDeleteRec.whiteName + "」（共 " + libPage.pendingDeleteRec.moveCount + " 手），此操作不可撤销。")
                      : ""
            }
            RowLayout {
                Layout.fillWidth: true
                Item { Layout.fillWidth: true }
                OpalButton { text: "取消"; onClicked: delConfirmSheet.close() }
                OpalButton {
                    text: "确认删除"; danger: true
                    onClicked: {
                        if (libPage.pendingDeleteRec) app.deleteRecord(libPage.pendingDeleteRec.id)
                        libPage.pendingDeleteRec = null
                        delConfirmSheet.close()
                    }
                }
            }
        }
    }

    OpalContextMenu {
        id: recCtxMenu
        onTriggered: function(aid) {
            const rec = libPage.ctxRecord
            if (!rec) return
            if (aid === "load") { app.loadRecordToArena(rec.id); desk.nav(0) }
            else if (aid === "star") app.toggleRecordStar(rec.id)
            else if (aid === "sgf") app.exportRecordSgfDialog(rec.id)
            else if (aid === "poster") app.exportRecordPosterDialog(rec.id)
            else if (aid === "delete") libPage.askDelete(rec)
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        anchors.topMargin: 6
        spacing: 12

        // Top Filter & Manual Save Actions Strip (HoshiToolbox OpalField Standard)
        OpalCard {
            Layout.fillWidth: true
            implicitHeight: 58
            curve: 16
            RowLayout {
                anchors { fill: parent; leftMargin: 12; rightMargin: 12 }
                spacing: 8
                OpalField {
                    id: searchInput
                    Layout.fillWidth: true
                    Layout.minimumWidth: 160
                    searchStyle: true
                    placeholderText: "搜索开局名称、职业棋手或胜负原因..."
                    onTextChanged: { libPage.searchQ = text; app.filterLibraryCat(text, libPage.starOnly, libPage.catFilter) }
                }
                OpalButton {
                    glyph: "save"
                    text: libPage.compactLib
                          ? (curMoves > 0 ? ("保存 (" + curMoves + ")") : "保存")
                          : (curMoves > 0 ? ("保存当前对局 (" + curMoves + "手)") : "保存当前对局")
                    hint: "手动保存当前对局至棋谱库"
                    primary: true; size: 12
                    onClicked: app.saveCurrentGameToLibrary()
                }
                OpalButton {
                    glyph: "star"
                    text: libPage.compactLib ? "收藏" : "仅看收藏"
                    hint: "仅显示收藏棋谱"
                    active: libPage.starOnly; size: 12
                    onClicked: { libPage.starOnly = !libPage.starOnly; app.filterLibraryCat(libPage.searchQ, libPage.starOnly, libPage.catFilter) }
                }
                OpalButton { glyph: "import"; text: libPage.compactLib ? "" : "导入 SGF"; hint: "导入本地 SGF/REN 棋谱"; size: 12; onClicked: app.importSgfDialog() }
                OpalButton { glyph: "export"; text: libPage.compactLib ? "" : "导出 SGF"; hint: "导出当前对局为 SGF"; size: 12; onClicked: app.exportSgfDialog() }
                OpalButton { glyph: "image";  text: libPage.compactLib ? "" : "导出海报"; hint: "导出当前对局高清海报"; size: 12; onClicked: app.exportPosterDialog() }
            }
        }

        // Category Quick-Filter Bar: All / 300 World Pro Classics / Personal Games
        RowLayout {
            z: 10
            Layout.fillWidth: true
            spacing: 10
            OpalTabs {
                Layout.preferredWidth: Math.min(396, Math.max(280, libPage.width - 36))
                labels: ["全部棋谱", "世界职业名局 (300)", "我的对局"]
                current: libPage.catFilter === "pro" ? 1 : (libPage.catFilter === "mine" ? 2 : 0)
                onChosen: function(i) {
                    libPage.catFilter = (i === 1 ? "pro" : (i === 2 ? "mine" : "all"))
                    app.filterLibraryCat(libPage.searchQ, libPage.starOnly, libPage.catFilter)
                }
            }
            OpalText {
                visible: libPage.width >= 760
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                elide: Text.ElideRight
                size: 12; color: ink.secondary
                text: "当前显示 " + app.records.length + " 局 · 右键任意棋谱可呼出快捷菜单，点「载入复盘」即可让 AI 逐手点评"
            }
        }

        // Empty State
        OpalCard {
            visible: app.records.length === 0
            Layout.fillWidth: true
            Layout.fillHeight: true
            curve: 18
            ColumnLayout {
                anchors.centerIn: parent
                spacing: 12
                Rectangle {
                    Layout.alignment: Qt.AlignHCenter
                    width: 56; height: 56; radius: 16; color: ink.selected
                    RenjuIcon { anchors.centerIn: parent; name: "library"; size: 26; tone: ink.accent }
                }
                OpalText {
                    Layout.alignment: Qt.AlignHCenter
                    text: libPage.searchQ || libPage.starOnly ? "未找到匹配的棋谱记录" : "本地棋谱库尚未收录对局"
                    size: 16; font.weight: Font.DemiBold
                }
                OpalText {
                    Layout.alignment: Qt.AlignHCenter
                    text: curMoves > 0
                          ? ("当前对弈舞台已有 " + curMoves + " 手对局，可立即手动保存归档；也可拖入 .sgf / .ren 文件导入。")
                          : "对弈中途或完赛后均可点击「保存」手动归档至本地 SQLite 棋谱库，也支持拖入 .sgf / .ren 棋谱文件。"
                    size: 12.5; color: ink.secondary
                }
                RowLayout {
                    Layout.alignment: Qt.AlignHCenter; spacing: 8
                    OpalButton {
                        visible: curMoves > 0
                        glyph: "save"; text: "立即保存当前对局 (" + curMoves + "手)"; primary: true
                        onClicked: app.saveCurrentGameToLibrary()
                    }
                    OpalButton { glyph: "arena"; text: "前往对弈舞台"; primary: curMoves === 0; onClicked: desk.nav(0) }
                    OpalButton { glyph: "import"; text: "导入本地棋谱"; onClicked: app.importSgfDialog() }
                }
            }
        }

        // Records List (supports hover elevation, double-click load & native macOS right-click context menu!)
        ListView {
            visible: app.records.length > 0
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 8
            model: app.records
            boundsBehavior: Flickable.DragAndOvershootBounds
            ScrollBar.vertical: OpalScrollBar {}

            delegate: OpalCard {
                id: recCard
                required property var modelData
                width: ListView.view.width - 8
                implicitHeight: 78
                curve: 15
                color: recHover.hovered ? ink.elevated : ink.card
                border.color: recHover.hovered ? ink.border : ink.hair
                Behavior on color { ColorAnimation { duration: 120 } }
                Behavior on border.color { ColorAnimation { duration: 120 } }

                HoverHandler { id: recHover }

                MouseArea {
                    anchors.fill: parent
                    acceptedButtons: Qt.RightButton
                    onClicked: function(mouse) {
                        libPage.ctxRecord = recCard.modelData
                        recCtxMenu.popupAt(recCard, mouse.x, mouse.y, [
                            { id: "load", label: "载入对弈舞台复盘", glyph: "radar" },
                            { id: "star", label: recCard.modelData.starred ? "取消收藏" : "收藏此棋谱", glyph: "star" },
                            { separator: true },
                            { id: "sgf", label: "导出标准 SGF 棋谱", glyph: "export" },
                            { id: "poster", label: "导出高清木盘海报", glyph: "image" },
                            { separator: true },
                            { id: "delete", label: "删除棋谱记录", glyph: "trash", danger: true }
                        ])
                    }
                }

                RowLayout {
                    anchors { fill: parent; leftMargin: 14; rightMargin: 12 }
                    spacing: 10

                    // Result / Status Badge
                    Rectangle {
                        Layout.preferredWidth: 48; Layout.preferredHeight: 46; radius: 12; clip: true
                        color: modelData.winner === 1 ? "#1b1e28" : (modelData.winner === 2 ? "#f2f3f7" : ink.wash)
                        border.width: 1; border.color: ink.border
                        OpalText {
                            anchors.centerIn: parent
                            text: modelData.winner === 1 ? "黑胜" : (modelData.winner === 2 ? "白胜" : (String(modelData.winReason || "").indexOf("进行中") >= 0 ? "进行中" : "和/存"))
                            size: 12; font.weight: Font.Bold
                            color: modelData.winner === 1 ? "#fbbf24" : (modelData.winner === 2 ? "#1d1d1f" : ink.accent)
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 3
                        RowLayout {
                            Layout.fillWidth: true; spacing: 8
                            OpalText {
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                elide: Text.ElideRight
                                text: modelData.blackName + "  vs  " + modelData.whiteName
                                size: 13.5; font.weight: Font.DemiBold
                            }
                            Rectangle {
                                visible: modelData.mode === "pro_classic"
                                Layout.preferredHeight: 20; Layout.preferredWidth: 58; radius: 6; clip: true; color: Qt.alpha(ink.warn, 0.18)
                                border.width: 1; border.color: Qt.alpha(ink.warn, 0.40)
                                OpalText { anchors.centerIn: parent; text: "职业名局"; size: 10; color: ink.warn; font.weight: Font.Bold }
                            }
                            Rectangle {
                                visible: !!modelData.openingCode
                                Layout.preferredHeight: 20; Layout.preferredWidth: Math.ceil(oLbl.implicitWidth) + 14; radius: 6; clip: true; color: ink.selected
                                OpalText { id: oLbl; anchors.centerIn: parent; text: modelData.openingCode + " " + modelData.openingName + "局"; size: 10.5; color: ink.link; font.weight: Font.DemiBold }
                            }
                            Rectangle {
                                visible: !!modelData.hasAnalysis
                                Layout.preferredHeight: 20; Layout.preferredWidth: 54; radius: 6; clip: true; color: Qt.alpha(ink.good, 0.16)
                                OpalText { anchors.centerIn: parent; text: "已复盘"; size: 10.5; color: ink.good; font.weight: Font.DemiBold }
                            }
                            OpalText { visible: !libPage.compactLib; text: modelData.createdAt; mono: true; size: 11; color: ink.muted }
                        }
                        OpalText {
                            Layout.fillWidth: true; Layout.minimumWidth: 0; elide: Text.ElideRight
                            size: 12; color: ink.secondary
                            text: "#" + modelData.id + " · 共 " + modelData.moveCount + " 手 · " + modelData.winReason
                        }
                    }

                    OpalButton {
                        glyph: "star"; quiet: true; active: !!modelData.starred
                        hint: modelData.starred ? "取消收藏" : "收藏棋谱"
                        onClicked: app.toggleRecordStar(modelData.id)
                    }
                    OpalButton {
                        glyph: "export"; text: libPage.compactLib ? "" : "SGF"; size: 11.5; implicitHeight: 31
                        hint: "导出本局 SGF 棋谱"
                        onClicked: app.exportRecordSgfDialog(modelData.id)
                    }
                    OpalButton {
                        glyph: "image"; text: libPage.compactLib ? "" : "海报"; size: 11.5; implicitHeight: 31
                        hint: "导出本局高清棋谱海报"
                        onClicked: app.exportRecordPosterDialog(modelData.id)
                    }
                    OpalButton {
                        glyph: "radar"; text: "载入复盘"; primary: true; size: 12; implicitHeight: 32
                        onClicked: {
                            app.loadRecordToArena(modelData.id)
                            desk.nav(0)
                        }
                    }
                    OpalButton {
                        glyph: "trash"; quiet: true; danger: true; hint: "删除记录"
                        onClicked: libPage.askDelete(recCard.modelData)
                    }
                }
            }
        }
    }
}
