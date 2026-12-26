import QtQuick
import QtQuick.Controls

// HoshiToolbox macOS Tahoe Pill-Thumb Slider
Slider {
    id: sl
    implicitHeight: 30
    leftPadding: 0
    rightPadding: 0
    hoverEnabled: true

    background: Rectangle {
        x: sl.leftPadding
        y: (sl.height - height) / 2
        width: sl.availableWidth
        height: 5
        radius: 3
        color: ink.dark ? "#383840" : "#d9dce6"

        Rectangle {
            width: sl.visualPosition * parent.width
            height: parent.height
            radius: 3
            color: ink.accent
        }
    }

    handle: Item {
        x: sl.leftPadding + sl.visualPosition * (sl.availableWidth - width)
        y: (sl.height - height) / 2
        width: 26
        height: 18
        scale: sl.pressed && !ink.reduced ? 1.08 : 1.0
        Behavior on scale {
            enabled: !ink.reduced
            NumberAnimation { duration: ink.duration(120); easing.type: Easing.OutCubic }
        }
        Rectangle {
            anchors.fill: parent
            anchors.topMargin: 1.5; anchors.bottomMargin: -1.5
            radius: 10
            color: "#38000000"
        }
        Rectangle {
            anchors.fill: parent
            radius: 10
            color: "#ffffff"
            border.width: sl.visualFocus ? 2 : 0.75
            border.color: sl.visualFocus ? ink.accent : "#28000000"
        }
    }
}
