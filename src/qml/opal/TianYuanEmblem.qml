import QtQuick

// Bespoke Obsidian & Champagne-Gold Renju App Emblem (1024x1024 HiDPI Hardware-Mipmapped Squircle)
Item {
    id: emblem
    property real size: 38
    width: size
    height: size
    implicitWidth: size
    implicitHeight: size

    Image {
        anchors.fill: parent
        source: Qt.resolvedUrl("../../assets/icons/tianyuan_icon.png")
        fillMode: Image.PreserveAspectFit
        smooth: true
        mipmap: true
        antialiasing: true
        asynchronous: false
    }
}
