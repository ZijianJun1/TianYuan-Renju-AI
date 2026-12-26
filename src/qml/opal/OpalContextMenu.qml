import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Native macOS-style Frosted Glass Right-Click Context Menu (exact HoshiToolbox Standard)
Popup {
    id: ctxMenu
    objectName: "opalContextMenu"
    parent: Overlay.overlay
    padding: 6
    focus: true
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    property var items: []
    signal triggered(string actionId)

    width: 220
    height: Math.min(420, menuCol.implicitHeight + 12)

    function popupAt(sourceItem, localX, localY, entries) {
        if (entries) items = entries
        const host = Overlay.overlay
        if (!host) { open(); return }
        const pt = sourceItem ? sourceItem.mapToItem(host, localX, localY) : Qt.point(localX, localY)
        const targetH = Math.min(420, Math.max(44, (items ? items.length : 1) * 30 + 12))
        x = Math.max(8, Math.min(host.width - width - 8, pt.x + 2))
        y = Math.max(8, Math.min(host.height - targetH - 8, pt.y + 2))
        open()
    }

    enter: Transition {
        ParallelAnimation {
            NumberAnimation { property: "opacity"; from: 0; to: 1; duration: ink.duration(130); easing.type: Easing.OutCubic }
            NumberAnimation { property: "scale"; from: 0.96; to: 1.0; duration: ink.duration(150); easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier }
        }
    }
    exit: Transition {
        NumberAnimation { property: "opacity"; to: 0; duration: ink.duration(90); easing.type: Easing.OutQuad }
    }

    background: Item {
        Rectangle {
            anchors.fill: parent
            anchors.topMargin: 4; anchors.bottomMargin: -5; anchors.leftMargin: 2; anchors.rightMargin: 2
            radius: 13
            color: ink.dark ? "#55000000" : "#1c0b162c"
        }
        Rectangle {
            anchors.fill: parent
            radius: 12
            color: ink.dark ? "#f222232c" : "#f7ffffff"
            border.width: 1
            border.color: ink.border
            Rectangle {
                anchors { left: parent.left; right: parent.right; top: parent.top; leftMargin: 12; rightMargin: 12; topMargin: 1 }
                height: 1
                color: ink.rimLight
            }
        }
    }

    contentItem: ColumnLayout {
        id: menuCol
        spacing: 2
        Repeater {
            model: ctxMenu.items
            delegate: Item {
                id: entryWrap
                required property var modelData
                readonly property bool isSep: !!modelData.separator
                Layout.fillWidth: true
                implicitHeight: isSep ? 9 : 30

                Rectangle {
                    visible: entryWrap.isSep
                    anchors.left: parent.left; anchors.right: parent.right
                    anchors.leftMargin: 8; anchors.rightMargin: 8
                    anchors.verticalCenter: parent.verticalCenter
                    height: 1
                    color: ink.hair
                }

                AbstractButton {
                    id: rowBtn
                    visible: !entryWrap.isSep
                    anchors.fill: parent
                    padding: 0; leftPadding: 9; rightPadding: 10; topPadding: 0; bottomPadding: 0
                    hoverEnabled: true
                    enabled: entryWrap.modelData.enabled !== false
                    onClicked: {
                        const aid = String(entryWrap.modelData.id || "")
                        ctxMenu.close()
                        if (aid) ctxMenu.triggered(aid)
                    }
                    background: Rectangle {
                        radius: 8
                        color: rowBtn.down ? ink.border : rowBtn.hovered ? ink.selected : "transparent"
                    }
                    contentItem: RowLayout {
                        spacing: 8
                        RenjuIcon {
                            visible: !!entryWrap.modelData.glyph
                            name: entryWrap.modelData.glyph || ""
                            size: 14
                            tone: !rowBtn.enabled ? ink.secondary : (entryWrap.modelData.danger ? ink.bad : (rowBtn.hovered ? ink.accent : ink.secondary))
                        }
                        OpalText {
                            Layout.fillWidth: true; Layout.minimumWidth: 0
                            text: entryWrap.modelData.label || ""
                            size: 12; font.weight: Font.Medium
                            color: !rowBtn.enabled ? ink.secondary : (entryWrap.modelData.danger ? ink.bad : ink.title)
                            elide: Text.ElideRight
                        }
                        OpalText {
                            visible: !!entryWrap.modelData.shortcut
                            text: entryWrap.modelData.shortcut || ""
                            size: 10.5; mono: true; color: ink.secondary
                        }
                    }
                }
            }
        }
    }
}
