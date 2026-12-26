import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

AbstractButton {
    id: control
    property string glyph: ""
    property string hint: ""
    property string confirmText: ""
    property bool confirming: false
    property bool primary: false
    property bool danger: false
    property bool quiet: false
    property bool aligned: false
    property bool trailingGlyph: false
    property bool active: checked
    property color tone: primary ? "#ffffff" : confirming ? ink.good : danger ? ink.bad : active ? ink.link : ink.title
    property real size: 13
    property int weight: -1
    property int iconSize: 17
    property int curve: 10
    readonly property string shownText: confirming && confirmText ? confirmText : text
    readonly property string shownGlyph: confirming ? "check" : glyph

    implicitWidth: Math.max(32, line.implicitWidth + (shownText ? 26 : 14))
    implicitHeight: 34
    focusPolicy: Qt.StrongFocus
    hoverEnabled: true
    Accessible.name: text || hint
    opacity: enabled ? 1.0 : 0.44
    Keys.onReturnPressed: click()
    onClicked: {
        if (confirmText !== "") {
            confirming = true
        }
    }

    Loader {
        active: control.confirming
        sourceComponent: Component {
            Timer {
                interval: 1500
                running: true
                onTriggered: control.confirming = false
            }
        }
    }

    Loader {
        active: control.hovered && control.hint !== "" && control.hint !== control.text && !control.pressed
        sourceComponent: Component {
            OpalToolTip {
                id: tip
                parent: control
                text: control.hint
                Timer { interval: 480; running: true; onTriggered: tip.open() }
            }
        }
    }

    background: Rectangle {
        radius: control.curve
        color: control.primary
               ? (control.down ? Qt.darker(ink.action, 1.18) : control.hovered ? Qt.lighter(ink.action, 1.08) : ink.action)
               : control.danger
                 ? (control.down ? Qt.alpha(ink.bad, 0.28) : control.hovered ? Qt.alpha(ink.bad, 0.18) : Qt.alpha(ink.bad, 0.10))
                 : control.down ? ink.border
                 : control.confirming ? Qt.alpha(ink.good, ink.dark ? 0.22 : 0.14)
                 : control.active ? ink.selected
                 : control.hovered ? ink.hover
                 : control.quiet ? "transparent" : ink.wash
        border.width: control.visualFocus ? 2 : (control.danger ? 1 : (!control.quiet && !control.primary ? 1 : 0))
        border.color: control.visualFocus ? ink.accent : (control.danger ? Qt.alpha(ink.bad, 0.35) : ink.hair)
        Behavior on color { enabled: !ink.reduced; ColorAnimation { duration: ink.duration(110) } }
        scale: control.down && !ink.reduced ? 0.98 : 1.0
        Behavior on scale {
            enabled: !ink.reduced
            NumberAnimation { duration: ink.duration(110); easing.type: Easing.OutCubic }
        }
    }

    contentItem: Item {
        clip: true
        RowLayout {
            id: line
            anchors.verticalCenter: parent.verticalCenter
            x: (control.aligned || control.trailingGlyph) ? 11 : Math.max(2, (parent.width - width) / 2)
            width: control.trailingGlyph
                   ? Math.max(0, parent.width - 20)
                   : Math.min(implicitWidth, Math.max(0, parent.width - (control.aligned ? 18 : 4)))
            spacing: 7
            RenjuIcon {
                visible: !!control.shownGlyph && !control.trailingGlyph
                Layout.preferredWidth: control.iconSize
                Layout.preferredHeight: control.iconSize
                name: control.shownGlyph
                size: control.iconSize
                tone: control.tone
            }
            OpalText {
                visible: !!control.shownText
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                maximumLineCount: 1
                elide: Text.ElideRight
                text: control.shownText
                size: control.size
                color: control.tone
                font.weight: control.weight >= 0
                    ? control.weight
                    : (control.primary || control.active || control.confirming ? Font.DemiBold : Font.Medium)
            }
            RenjuIcon {
                visible: !!control.shownGlyph && control.trailingGlyph
                Layout.preferredWidth: control.iconSize
                Layout.preferredHeight: control.iconSize
                name: control.shownGlyph
                size: control.iconSize
                tone: control.active || control.primary ? control.tone : ink.secondary
            }
        }
    }
}
