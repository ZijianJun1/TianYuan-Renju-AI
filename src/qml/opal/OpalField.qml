import QtQuick
import QtQuick.Controls

// HoshiToolbox macOS Tahoe Input & Search Field
TextField {
    id: field
    property bool searchStyle: false
    font.family: ink.face
    font.pixelSize: 14
    font.weight: Font.Medium
    font.hintingPreference: Font.PreferNoHinting
    renderType: Text.CurveRendering
    color: ink.title
    placeholderTextColor: ink.secondary
    selectionColor: ink.action
    selectedTextColor: "#ffffff"
    leftPadding: searchStyle ? 34 : 11
    rightPadding: searchStyle && text.length > 0 ? 32 : 11
    implicitHeight: 36
    selectByMouse: true
    clip: true

    Keys.onEscapePressed: function(event) {
        if (searchStyle && text.length > 0) {
            clear()
            event.accepted = true
        } else {
            event.accepted = false
        }
    }

    RenjuIcon {
        visible: field.searchStyle
        anchors.left: parent.left
        anchors.leftMargin: 11
        anchors.verticalCenter: parent.verticalCenter
        name: "search"
        size: 15
        tone: field.activeFocus ? ink.accent : ink.secondary
    }

    AbstractButton {
        id: clearBtn
        visible: field.searchStyle && field.text.length > 0
        anchors.right: parent.right
        anchors.rightMargin: 7
        anchors.verticalCenter: parent.verticalCenter
        width: 20; height: 20
        hoverEnabled: true
        Accessible.name: "清除搜索"
        onClicked: { field.clear(); field.forceActiveFocus() }
        background: Rectangle {
            radius: 10
            color: clearBtn.pressed ? ink.border : clearBtn.hovered ? ink.hover : ink.wash
        }
        contentItem: Item {
            RenjuIcon { anchors.centerIn: parent; name: "close"; size: 11; tone: ink.secondary }
        }
    }

    background: Item {
        Rectangle {
            visible: field.activeFocus
            anchors.fill: parent
            anchors.margins: -2
            radius: 12
            color: "transparent"
            border.width: 3
            border.color: Qt.alpha(ink.accent, ink.dark ? 0.30 : 0.20)
        }
        Rectangle {
            anchors.fill: parent
            radius: 10
            color: field.activeFocus ? ink.card : ink.wash
            border.width: field.activeFocus ? 1.5 : 1
            border.color: field.activeFocus ? ink.accent : ink.hair
            Behavior on color { ColorAnimation { duration: ink.duration(120) } }
        }
    }
}
