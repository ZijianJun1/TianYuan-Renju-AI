import QtQuick
import QtQuick.Controls

// HoshiToolbox Elevated Floating ToolTip
ToolTip {
    id: tip
    delay: 500
    timeout: 4500
    topPadding: 5
    bottomPadding: 5
    leftPadding: 10
    rightPadding: 10

    enter: Transition {
        NumberAnimation { property: "opacity"; from: 0.0; to: 1.0; duration: ink.duration(120); easing.type: Easing.OutCubic }
    }
    exit: Transition {
        NumberAnimation { property: "opacity"; from: 1.0; to: 0.0; duration: ink.duration(90); easing.type: Easing.OutQuad }
    }

    contentItem: Text {
        text: tip.text
        font.family: ink.face
        font.pixelSize: 12
        font.weight: Font.Medium
        font.hintingPreference: Font.PreferNoHinting
        renderType: Text.CurveRendering
        color: ink.title
    }

    background: Rectangle {
        radius: 8
        color: ink.dark ? "#f0282830" : "#f7ffffff"
        border.width: 1
        border.color: ink.border
        Rectangle {
            z: -1
            anchors.fill: parent
            anchors.topMargin: 2; anchors.bottomMargin: -3; anchors.leftMargin: 1; anchors.rightMargin: 1
            radius: 9
            color: ink.shadow
        }
    }
}
