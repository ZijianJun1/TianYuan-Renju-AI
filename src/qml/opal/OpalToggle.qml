import QtQuick
import QtQuick.Controls

// HoshiToolbox macOS Tahoe Switch
AbstractButton {
    id: toggle
    checkable: true
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    implicitWidth: 42
    implicitHeight: 24
    Accessible.role: Accessible.CheckBox
    Accessible.checked: checked
    opacity: enabled ? 1.0 : 0.44
    Keys.onReturnPressed: click()

    background: Rectangle {
        id: track
        radius: height / 2
        color: toggle.checked
               ? (toggle.down ? Qt.darker(ink.accent, 1.12) : toggle.hovered ? Qt.lighter(ink.accent, 1.06) : ink.accent)
               : (toggle.hovered ? (ink.dark ? "#46464f" : "#c6cad6") : (ink.dark ? "#36363e" : "#d5d9e3"))
        border.width: toggle.visualFocus ? 2 : 1
        border.color: toggle.visualFocus ? ink.link : (toggle.checked ? Qt.alpha("#ffffff", 0.16) : ink.hair)
        Behavior on color { ColorAnimation { duration: ink.duration(150) } }

        // Soft drop shadow beneath thumb
        Rectangle {
            x: thumb.x
            y: thumb.y + 1
            width: thumb.width
            height: thumb.height
            radius: height / 2
            color: "#38000000"
        }

        Rectangle {
            id: thumb
            readonly property real pad: 2.5
            readonly property real thumbW: toggle.down && !ink.reduced ? 23 : 19
            y: (track.height - height) / 2
            height: 19
            width: thumbW
            x: toggle.checked ? track.width - width - pad : pad
            radius: height / 2
            color: "#ffffff"
            border.width: 0.5
            border.color: "#18000000"

            Behavior on x {
                enabled: !ink.reduced
                SpringAnimation { spring: ink.springSnappy; damping: ink.dampingSnappy }
            }
            Behavior on width {
                enabled: !ink.reduced
                NumberAnimation { duration: 110; easing.type: Easing.OutCubic }
            }
        }
    }

    contentItem: Item {}
}
