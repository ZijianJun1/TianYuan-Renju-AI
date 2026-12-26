import QtQuick

Text {
    property real size: 13
    property bool mono: false
    color: ink.title
    font.family: mono ? ink.monoFace : ink.face
    font.pixelSize: Math.round(size)
    font.weight: Font.Medium
    font.hintingPreference: Font.PreferNoHinting
    font.features: mono ? ({ "tnum": 1 }) : ({})
    textFormat: Text.PlainText
    elide: wrapMode === Text.NoWrap ? Text.ElideRight : Text.ElideNone
    verticalAlignment: Text.AlignVCenter
    renderType: Text.CurveRendering
}
