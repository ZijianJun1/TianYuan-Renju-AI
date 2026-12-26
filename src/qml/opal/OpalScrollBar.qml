import QtQuick
import QtQuick.Controls

// HoshiToolbox Auto-Fading macOS Overlay ScrollBar
ScrollBar {
    id: bar
    policy: ScrollBar.AsNeeded
    hoverEnabled: true
    padding: 2
    readonly property bool verticalBar: orientation === Qt.Vertical
    implicitWidth: verticalBar ? 10 : 0
    implicitHeight: verticalBar ? 0 : 10

    background: Item {}

    contentItem: Item {
        Rectangle {
            id: thumb
            readonly property bool expanded: bar.hovered || bar.pressed
            property real thickness: expanded ? 6.5 : 4.0
            anchors.centerIn: parent
            width: bar.verticalBar ? thickness : parent.width
            height: bar.verticalBar ? parent.height : thickness
            radius: thickness / 2
            color: ink.dark ? "#ffffff" : "#1d1d1f"
            opacity: bar.pressed ? 0.64 : bar.hovered ? 0.44 : bar.active ? 0.24 : 0.0

            Behavior on thickness {
                enabled: !ink.reduced
                NumberAnimation { duration: 140; easing.type: Easing.OutCubic }
            }
            Behavior on opacity {
                enabled: !ink.reduced
                NumberAnimation { duration: 180; easing.type: Easing.OutCubic }
            }
        }
    }
}
