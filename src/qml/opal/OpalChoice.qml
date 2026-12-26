import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// HoshiToolbox macOS Tahoe Liquid Glass Popup Choice Control
// Supports both compact 1-line items {id, name} and rich 2-line Apple items {id, name, sub, tag, buttonText}!
OpalButton {
    id: chooser
    property var choices: [] // [{id, name, sub?, tag?, buttonText?}]
    property var currentVal: ""
    property string emptyLabel: "选择"
    property double lastClosedAt: 0
    signal chosen(var value)

    readonly property var selected: {
        for (let i = 0; i < choices.length; i++) {
            if (String(choices[i].id) === String(currentVal)) return choices[i]
        }
        return choices.length > 0 ? choices[0] : null
    }
    readonly property int selectedIndex: {
        for (let i = 0; i < choices.length; i++) {
            if (String(choices[i].id) === String(currentVal)) return i
        }
        return -1
    }
    readonly property bool richMenu: {
        for (let i = 0; i < choices.length; i++) {
            if (choices[i] && choices[i].sub) return true
        }
        return false
    }

    text: selected ? (selected.buttonText || selected.name) : emptyLabel
    hint: selected && selected.sub ? (selected.name + " · " + selected.sub) : text
    glyph: "down"
    iconSize: 13
    size: 12.5
    aligned: true
    trailingGlyph: true

    onClicked: {
        if (menuLoader.item && menuLoader.item.visible) {
            menuLoader.item.close()
        } else if (Date.now() - lastClosedAt > 240) {
            if (!menuLoader.active) menuLoader.active = true
            else if (menuLoader.item) menuLoader.item.open()
        }
    }

    Loader {
        id: menuLoader
        active: false
        onLoaded: item.open()
        sourceComponent: Component {
            Popup {
                id: menu
                parent: Overlay.overlay
                padding: 6
                focus: true
                width: Math.min(Math.max(chooser.richMenu ? 336 : 236, chooser.width), desk.width - 24)
                height: Math.min(chooser.richMenu ? 426 : 336, desk.height * 0.70, list.contentHeight + 12)
                property int _posTick: 0
                readonly property point pos: {
                    const _t = _posTick
                    return chooser.mapToItem(parent, 0, 0)
                }
                onAboutToShow: _posTick += 1
                onClosed: chooser.lastClosedAt = Date.now()
                x: Math.min(parent.width - width - 8, Math.max(8, pos.x + chooser.width - width))
                y: pos.y + height + chooser.height + 4 > parent.height ? Math.max(8, pos.y - height - 4) : pos.y + chooser.height + 4

                enter: Transition {
                    ParallelAnimation {
                        NumberAnimation { property: "opacity"; from: 0; to: 1; duration: ink.duration(140); easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier }
                        NumberAnimation { property: "scale"; from: 0.96; to: 1.0; duration: ink.duration(170); easing.type: Easing.BezierSpline; easing.bezierCurve: ink.appleBezier }
                    }
                }
                exit: Transition {
                    ParallelAnimation {
                        NumberAnimation { property: "opacity"; to: 0; duration: ink.duration(100); easing.type: Easing.OutQuad }
                        NumberAnimation { property: "scale"; to: 0.96; duration: ink.duration(100); easing.type: Easing.OutQuad }
                    }
                }

                background: OpalGlass {
                    sampleContent: true
                    frosted: true
                    curve: 14
                    veilOpacity: ink.dark ? 0.84 : 0.90
                    region: Qt.rect(menu.x, menu.y, menu.width, menu.height)
                }

                onOpened: {
                    const idx = chooser.selectedIndex
                    list.currentIndex = idx
                    if (idx >= 0) list.positionViewAtIndex(idx, ListView.Contain)
                    list.forceActiveFocus()
                }

                contentItem: ListView {
                    id: list
                    model: chooser.choices
                    clip: true
                    spacing: chooser.richMenu ? 3 : 2
                    boundsBehavior: Flickable.DragAndOvershootBounds
                    ScrollBar.vertical: OpalScrollBar {}
                    Keys.onReturnPressed: if (currentItem) currentItem.click()
                    delegate: AbstractButton {
                        id: optBtn
                        required property var modelData
                        required property int index
                        readonly property bool isChosen: String(modelData.id) === String(chooser.currentVal)
                        readonly property bool hasSub: !!(modelData && modelData.sub)
                        width: list.width - 2
                        height: hasSub ? 50 : 34
                        hoverEnabled: true
                        onClicked: { menu.close(); chooser.chosen(modelData.id) }

                        background: Rectangle {
                            radius: 10
                            color: optBtn.down ? ink.border
                                 : optBtn.isChosen ? ink.selected
                                 : optBtn.hovered ? ink.hover
                                 : "transparent"
                            border.width: optBtn.isChosen ? 1 : 0
                            border.color: optBtn.isChosen ? Qt.alpha(ink.accent, 0.35) : "transparent"
                            Behavior on color { enabled: !ink.reduced; ColorAnimation { duration: ink.duration(100) } }
                        }

                        contentItem: RowLayout {
                            anchors { fill: parent; leftMargin: 11; rightMargin: 10 }
                            spacing: 8

                            ColumnLayout {
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                spacing: optBtn.hasSub ? 2 : 0
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    OpalText {
                                        Layout.fillWidth: true
                                        Layout.minimumWidth: 0
                                        elide: Text.ElideRight
                                        text: optBtn.modelData.name || ""
                                        size: 12.5
                                        color: optBtn.isChosen ? ink.link : ink.title
                                        font.weight: optBtn.isChosen ? Font.DemiBold : Font.Medium
                                    }
                                    Rectangle {
                                        visible: !!(optBtn.modelData && optBtn.modelData.tag)
                                        Layout.preferredHeight: 18
                                        Layout.preferredWidth: Math.ceil(tagLbl.implicitWidth) + 10
                                        radius: 5
                                        color: optBtn.isChosen ? Qt.alpha(ink.accent, ink.dark ? 0.28 : 0.16) : ink.wash
                                        border.width: 1
                                        border.color: optBtn.isChosen ? Qt.alpha(ink.accent, 0.42) : ink.hair
                                        OpalText {
                                            id: tagLbl
                                            anchors.centerIn: parent
                                            text: (optBtn.modelData && optBtn.modelData.tag) || ""
                                            size: 9.5
                                            mono: true
                                            font.weight: Font.DemiBold
                                            color: optBtn.isChosen ? ink.link : ink.secondary
                                        }
                                    }
                                }
                                OpalText {
                                    visible: optBtn.hasSub
                                    Layout.fillWidth: true
                                    Layout.minimumWidth: 0
                                    elide: Text.ElideRight
                                    text: (optBtn.modelData && optBtn.modelData.sub) || ""
                                    size: 10.5
                                    color: ink.secondary
                                }
                            }

                            RenjuIcon {
                                visible: optBtn.isChosen
                                Layout.preferredWidth: 13
                                Layout.preferredHeight: 13
                                name: "check"
                                size: 13
                                tone: ink.link
                            }
                        }
                    }
                }
            }
        }
    }
}
