import QtQuick

Item {
    id: glass
    property real curve: 19
    property bool frosted: false
    property bool sampleContent: false
    property real bend: 0
    property real veilOpacity: -1
    property Item backgroundPlane: sampleContent && desk.contentPlane ? desk.contentPlane : desk.plate
    property rect region: Qt.rect(0, 0, width, height)
    readonly property real resolvedCurve: Math.min(curve, Math.min(width, height) * 0.5)
    readonly property bool optical: !ink.opaque && GraphicsInfo.api !== GraphicsInfo.Software && width > 0 && height > 0 && backgroundPlane !== null
    readonly property color fallback: frosted ? ink.glassTint : Qt.tint(ink.elevated, Qt.alpha(ink.glassTint, 0.55))
    readonly property real resolvedVeil: veilOpacity >= 0 ? veilOpacity : (sampleContent ? (ink.dark ? 0.64 : 0.72) : frosted ? (ink.dark ? 0.66 : 0.74) : (ink.dark ? 0.50 : 0.56))

    // Soft macOS ambient drop shadow for floating glass panels
    Rectangle {
        visible: glass.sampleContent || glass.frosted
        anchors.fill: parent
        anchors.topMargin: 3; anchors.bottomMargin: -4; anchors.leftMargin: 1; anchors.rightMargin: 1
        radius: glass.resolvedCurve + 1
        color: ink.shadow
        opacity: glass.sampleContent ? 0.95 : 0.55
    }

    Rectangle {
        anchors.fill: parent
        radius: glass.resolvedCurve
        color: glass.fallback
        border.width: 1
        border.color: glass.sampleContent ? ink.border : ink.hair
        visible: !glass.optical
    }

    Loader {
        anchors.fill: parent
        active: glass.optical && (!glass.sampleContent || glass.visible)
        sourceComponent: Component {
            ShaderEffect {
                id: lens
                objectName: "opalLens"
                property variant plate: ShaderEffectSource {
                    id: src
                    sourceItem: glass.backgroundPlane
                    sourceRect: glass.region
                    textureSize: Qt.size(Math.max(4, Math.ceil(glass.width / 3)), Math.max(4, Math.ceil(glass.height / 3)))
                    smooth: true
                    recursive: false
                    live: glass.sampleContent && glass.visible
                    Component.onCompleted: if (!live) scheduleUpdate()
                    onSourceRectChanged: if (!live) scheduleUpdate()
                    onTextureSizeChanged: if (!live) scheduleUpdate()
                    onSourceItemChanged: if (!live) scheduleUpdate()
                }
                Connections {
                    target: ink
                    enabled: !glass.sampleContent
                    function onDarkChanged() { src.scheduleUpdate() }
                    function onAccentChanged() { src.scheduleUpdate() }
                    function onSceneThemeChanged() { src.scheduleUpdate() }
                    function onSurfaceChanged() { src.scheduleUpdate() }
                }
                Connections {
                    target: desk
                    enabled: !glass.sampleContent
                    function onWidthChanged() { src.scheduleUpdate() }
                    function onHeightChanged() { src.scheduleUpdate() }
                }
                property vector2d dimensions: Qt.vector2d(width, height)
                property vector2d pointer: Qt.vector2d(hover.point.position.x / Math.max(1, width), hover.point.position.y / Math.max(1, height))
                property vector4d frost: Qt.vector4d(glass.fallback.r, glass.fallback.g, glass.fallback.b, glass.resolvedVeil)
                property real curve: glass.resolvedCurve
                property real glint: hover.hovered && !ink.reduced ? 1 : 0
                property real bend: glass.bend
                property real darkMode: ink.dark ? 1.0 : 0.0
                fragmentShader: "glass.frag.qsb"
                Behavior on glint { NumberAnimation { duration: ink.duration(140) } }
                HoverHandler { id: hover; enabled: !ink.reduced }
            }
        }
    }

    // Subtle crisp glass rim hairline (exact 0.00px match to roundedRectSdf)
    Rectangle {
        visible: glass.optical
        anchors.fill: parent
        radius: glass.resolvedCurve
        color: "transparent"
        border.width: 1
        border.color: glass.sampleContent ? ink.border : ink.hair
    }
}
