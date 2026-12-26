import QtQuick

Rectangle {
    id: card
    property int curve: 16
    property bool rimSheen: true
    radius: curve
    color: ink.card
    border.width: 1
    border.color: ink.hair

    // Subtle macOS top specular hairline highlight
    Rectangle {
        visible: card.rimSheen && card.width > 36
        anchors {
            left: parent.left; right: parent.right; top: parent.top
            leftMargin: Math.min(card.curve, 16)
            rightMargin: Math.min(card.curve, 16)
            topMargin: 1
        }
        height: 1
        color: ink.rimLight
        opacity: ink.dark ? 0.24 : 0.65
    }
}
