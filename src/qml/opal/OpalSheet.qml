import QtQuick
import QtQuick.Controls

Popup {
    id: dialog
    parent: Overlay.overlay
    anchors.centerIn: parent
    modal: true
    focus: true
    padding: 20
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    Overlay.modal: Rectangle {
        color: ink.dark ? "#76000000" : "#2c091428"
    }

    background: OpalGlass {
        sampleContent: true
        frosted: true
        curve: 22
        veilOpacity: ink.dark ? 0.72 : 0.80
        region: Qt.rect(dialog.x, dialog.y, dialog.width, dialog.height)
    }

    enter: Transition {
        ParallelAnimation {
            NumberAnimation { property: "opacity"; from: 0; to: 1; duration: ink.duration(180); easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier }
            NumberAnimation { property: "scale"; from: 0.96; to: 1.0; duration: ink.duration(200); easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier }
        }
    }
    exit: Transition {
        ParallelAnimation {
            NumberAnimation { property: "opacity"; to: 0; duration: ink.duration(120); easing.type: Easing.OutQuad }
            NumberAnimation { property: "scale"; to: 0.96; duration: ink.duration(120); easing.type: Easing.OutQuad }
        }
    }
}
