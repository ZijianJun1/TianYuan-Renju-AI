import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: pane
    property int dragWidth: 0
    readonly property bool dragging: handle.pressed
    readonly property bool slim: desk.compact || width < 173
    radius: 19
    border.width: 0
    color: "transparent"

    OpalGlass {
        anchors.fill: parent
        frosted: true
        region: Qt.rect(pane.x, pane.y, width, height)
        bend: handle.pressed && !ink.reduced ? 1 : 0
        Behavior on bend { NumberAnimation { duration: ink.duration(290); easing.type: Easing.OutBack } }
    }

    component NavItem: OpalButton {
        required property var row
        width: menuCol.width
        implicitHeight: 36
        curve: 11
        iconSize: 18
        active: desk.page === row.page
        glyph: row.glyph
        objectName: "navPage_" + row.page
        hint: row.title
        text: pane.slim ? "" : row.title
        aligned: !pane.slim
        quiet: true
        size: 14
        weight: active ? Font.DemiBold : Font.Medium
        onClicked: desk.nav(row.page)
    }

    component Caption: OpalText {
        color: ink.secondary
        font.weight: Font.DemiBold
        size: 11
        width: menuCol.width
        leftPadding: 11
        topPadding: 14
        bottomPadding: 4
        visible: !pane.slim
    }

    // Window drag top strip inside rail
    MouseArea {
        width: parent.width; height: 50
        onPressed: function(m) { if (m.button === Qt.LeftButton) desk.startSystemMove() }
        onDoubleClicked: desk.zoom()
    }

    // Brand Emblem below macOS traffic lights
    RowLayout {
        visible: !pane.slim
        anchors { left: parent.left; right: parent.right; top: parent.top; leftMargin: 15; rightMargin: 14; topMargin: 52 }
        spacing: 10
        Rectangle {
            width: 32; height: 32; radius: 9
            gradient: Gradient {
                GradientStop { position: 0.0; color: "#f6b84b" }
                GradientStop { position: 1.0; color: "#c97a00" }
            }
            border.width: 0.8; border.color: "#44ffffff"
            OpalText { anchors.centerIn: parent; text: "天"; size: 15.5; font.weight: Font.Bold; color: "#141008" }
        }
        ColumnLayout {
            Layout.fillWidth: true; Layout.minimumWidth: 0; spacing: 1
            OpalText { text: "天元 · 连珠"; size: 14; font.weight: Font.DemiBold; Layout.fillWidth: true }
            OpalText {
                text: ((app.gpuState.active || app.gpuState.warming) ? "AlphaRenju 7.0 · " : "v7.0 CPU · ") + "Elo " + app.labState.latestElo
                size: 11; color: ink.secondary; mono: true; Layout.fillWidth: true
            }
        }
    }

    Flickable {
        anchors {
            left: parent.left; right: parent.right
            top: parent.top; bottom: bottomDiv.top
            leftMargin: 9; rightMargin: 9
            topMargin: pane.slim ? 56 : 98
            bottomMargin: 8
        }
        clip: true
        contentHeight: menuCol.implicitHeight
        boundsBehavior: Flickable.DragAndOvershootBounds
        ScrollBar.vertical: OpalScrollBar {}

        Column {
            id: menuCol
            width: parent.width
            spacing: 2

            Caption { text: "核心空间"; topPadding: 2 }

            Repeater {
                model: desk.sections
                delegate: NavItem { required property var modelData; row: modelData }
            }

            Caption { text: "棋盘材质" }

            GridLayout {
                visible: !pane.slim
                width: menuCol.width - 6
                x: 3
                columns: 2
                columnSpacing: 6
                rowSpacing: 6
                Repeater {
                    model: [
                        { id: "kaya",     name: "本榧金木", swatch: "#d9ac52" },
                        { id: "walnut",   name: "胡桃深木", swatch: "#754f33" },
                        { id: "jade",     name: "青瓷玉石", swatch: "#b8d2c6" },
                        { id: "graphite", name: "欧泊石墨", swatch: "#2a2d37" }
                    ]
                    delegate: AbstractButton {
                        id: boardSwBtn
                        required property var modelData
                        Layout.fillWidth: true
                        implicitHeight: 31
                        hoverEnabled: true
                        onClicked: app.setOption("boardTheme", modelData.id)
                        readonly property bool chosen: app.options.boardTheme === modelData.id
                        scale: down && !ink.reduced ? 0.97 : 1.0
                        Behavior on scale { enabled: !ink.reduced; NumberAnimation { duration: 100; easing.type: Easing.OutCubic } }
                        background: Rectangle {
                            radius: 9
                            color: boardSwBtn.chosen ? ink.selected : (boardSwBtn.hovered ? ink.hover : ink.wash)
                            border.width: boardSwBtn.chosen ? 1.5 : 1
                            border.color: boardSwBtn.chosen ? ink.accent : ink.hair
                            Behavior on color { ColorAnimation { duration: 110 } }
                        }
                        contentItem: RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 6; spacing: 6
                            Rectangle {
                                width: 11; height: 11; radius: 5.5; color: modelData.swatch
                                border.width: 0.8; border.color: "#44000000"
                            }
                            OpalText {
                                Layout.fillWidth: true; Layout.minimumWidth: 0; text: modelData.name; size: 11.5
                                color: boardSwBtn.chosen ? ink.link : ink.title
                                font.weight: boardSwBtn.chosen ? Font.DemiBold : Font.Medium
                            }
                        }
                    }
                }
            }

            Caption { text: "旗舰场景" }

            OpalButton {
                visible: !pane.slim
                width: menuCol.width
                implicitHeight: 34
                curve: 11
                glyph: "palette"
                iconSize: 16
                text: ink.themeLabel
                hint: "切换 4 套旗舰场景主题"
                quiet: true
                aligned: true
                size: 12.5
                tone: ink.sceneTheme === "opal" ? ink.secondary : ink.link
                onClicked: desk.settingsAt(0)
            }
        }
    }

    Rectangle {
        id: bottomDiv
        anchors { left: parent.left; right: parent.right; bottom: bottomBar.top; leftMargin: 12; rightMargin: 12; bottomMargin: 6 }
        height: 1; color: ink.hair
    }

    Column {
        id: bottomBar
        anchors { left: parent.left; right: parent.right; bottom: parent.bottom; margins: 9 }
        spacing: 2
        OpalButton {
            width: parent.width
            implicitHeight: 34; curve: 11; iconSize: 17
            glyph: app.options.soundEnabled ? "sound" : "mute"
            text: pane.slim ? "" : (app.options.soundEnabled ? "木石音效 · 开" : "音效已静音")
            hint: "切换木石落子音效"
            quiet: true; aligned: !pane.slim; size: 13
            onClicked: app.setOption("soundEnabled", !app.options.soundEnabled)
        }
        OpalButton {
            width: parent.width
            implicitHeight: 36; curve: 11; iconSize: 18
            objectName: "opalSettingsBtn"
            glyph: "settings"
            text: pane.slim ? "" : "设置"
            hint: "偏好设置 (Ctrl+,)"
            quiet: true; aligned: !pane.slim; size: 14
            active: desk.page === -1
            weight: active ? Font.DemiBold : Font.Medium
            onClicked: desk.settingsAt(0)
        }
    }

    // Sidebar Drag Width Handle
    MouseArea {
        id: handle
        width: 7
        anchors.right: parent.right
        height: parent.height
        enabled: !pane.slim
        cursorShape: Qt.SplitHCursor
        onPositionChanged: function(mouse) {
            if (pressed) pane.dragWidth = Math.round(Math.max(192, Math.min(300, x + mouse.x)))
        }
        onReleased: {
            if (pane.dragWidth) app.setOption("sidebar", pane.dragWidth)
            pane.dragWidth = 0
        }
        onCanceled: pane.dragWidth = 0
        onDoubleClicked: app.setOption("sidebar", 224)
    }
}
