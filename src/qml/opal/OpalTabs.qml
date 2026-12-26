import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: tabs
    property var labels: []
    property int current: 0
    signal chosen(int index)
    implicitHeight: 36
    implicitWidth: Math.max(100, labels.length * 76)
    color: ink.wash
    radius: height / 2
    border.width: 1
    border.color: ink.hair

    // Floating macOS Tahoe full-capsule spring indicator (HoshiToolbox Standard)
    Item {
        id: pillBox
        visible: tabs.current >= 0 && tabs.labels.length > 0
        x: 3 + (tabs.width - 6) * Math.max(0, tabs.current) / Math.max(1, tabs.labels.length)
        y: 3
        width: (tabs.width - 6) / Math.max(1, tabs.labels.length)
        height: tabs.height - 6
        Behavior on x {
            enabled: !ink.reduced
            SpringAnimation { spring: ink.springSnappy; damping: ink.dampingSnappy }
        }
        Rectangle {
            anchors.fill: parent
            anchors.topMargin: 1; anchors.bottomMargin: -1
            radius: height / 2
            color: ink.shadow
            opacity: 0.72
        }
        Rectangle {
            anchors.fill: parent
            radius: height / 2
            color: ink.dark ? "#3b3c46" : "#ffffff"
            border.width: 1
            border.color: ink.dark ? "#30ffffff" : "#180c1425"
            Rectangle {
                anchors {
                    left: parent.left; right: parent.right; top: parent.top
                    leftMargin: Math.min(parent.width * 0.35, parent.height / 2)
                    rightMargin: Math.min(parent.width * 0.35, parent.height / 2)
                    topMargin: 1
                }
                height: 1
                color: ink.rimLight
                opacity: ink.dark ? 0.35 : 0.75
            }
        }
    }

    RowLayout {
        anchors.fill: parent
        anchors.margins: 3
        spacing: 0
        Repeater {
            model: tabs.labels
            delegate: OpalButton {
                required property int index
                required property string modelData
                objectName: tabs.objectName + "Tab" + index
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.preferredWidth: 1
                text: modelData
                hint: text
                size: 12
                quiet: true
                curve: Math.round(height / 2)
                tone: index === tabs.current ? ink.title : ink.secondary
                weight: index === tabs.current ? Font.DemiBold : Font.Medium
                Accessible.role: Accessible.RadioButton
                Accessible.checked: index === tabs.current
                onClicked: tabs.chosen(index)
            }
        }
    }
}
