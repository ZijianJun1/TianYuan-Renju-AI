import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// HoshiToolbox 2-Column macOS Keyboard Shortcuts Sheet (Ctrl+/)
OpalSheet {
    id: sheet
    objectName: "opalShortcutsSheet"
    width: Math.min(688, desk.width - 80)
    height: Math.min(520, desk.height - 64)

    component KeyRow: RowLayout {
        property string label: ""
        property var keys: []
        Layout.fillWidth: true
        spacing: 8
        OpalText { Layout.fillWidth: true; text: label; size: 13 }
        Row {
            spacing: 4
            Repeater {
                model: keys
                delegate: Rectangle {
                    required property string modelData
                    radius: 6; height: 24; width: Math.max(24, cap.implicitWidth + 12)
                    color: ink.wash; border.width: 1; border.color: ink.hair
                    OpalText {
                        id: cap; anchors.centerIn: parent; text: modelData
                        size: 11; mono: true; font.weight: Font.Medium; color: ink.title
                    }
                }
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 14

        RowLayout {
            Layout.fillWidth: true; spacing: 10
            Rectangle {
                width: 34; height: 34; radius: 10; color: ink.selected
                RenjuIcon { anchors.centerIn: parent; name: "keyboard"; size: 18; tone: ink.accent }
            }
            ColumnLayout {
                Layout.fillWidth: true; spacing: 1
                OpalText { Layout.fillWidth: true; text: "键盘快捷键"; size: 18; font.weight: Font.DemiBold }
                OpalText { Layout.fillWidth: true; text: "按 Ctrl + / 或 Esc 随时关闭"; size: 12; color: ink.secondary }
            }
            Item { Layout.fillWidth: true }
            OpalButton { glyph: "close"; quiet: true; hint: "关闭"; onClicked: sheet.close() }
        }

        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

        RowLayout {
            Layout.fillWidth: true; Layout.fillHeight: true; spacing: 24

            ColumnLayout {
                Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.alignment: Qt.AlignTop; spacing: 10
                OpalText { text: "聚焦与窗口导航"; size: 12; color: ink.secondary; font.weight: Font.DemiBold }
                KeyRow { label: "Spotlight 全局搜索"; keys: ["Ctrl", "K"] }
                KeyRow { label: "切换侧栏形态"; keys: ["Ctrl", "B"] }
                KeyRow { label: "展开/收起右侧控制面板"; keys: ["Ctrl", "I"] }
                KeyRow { label: "偏好设置与主题画廊"; keys: ["Ctrl", ","] }
                KeyRow { label: "快捷键速查表"; keys: ["Ctrl", "/"] }
                KeyRow { label: "历史后退 / 前进"; keys: ["Alt", "← / →"] }
                KeyRow { label: "禅意专注模式"; keys: ["F"] }
            }

            Rectangle { Layout.fillHeight: true; width: 1; color: ink.hair }

            ColumnLayout {
                Layout.fillWidth: true; Layout.preferredWidth: 1; Layout.alignment: Qt.AlignTop; spacing: 10
                OpalText { text: "空间切换与对弈控制"; size: 12; color: ink.secondary; font.weight: Font.DemiBold }
                KeyRow { label: "对弈舞台 / 棋谱库 / 26 开局"; keys: ["Ctrl", "1 / 2 / 3"] }
                KeyRow { label: "开始新对局"; keys: ["Ctrl", "N"] }
                KeyRow { label: "协议安全悔棋"; keys: ["Ctrl", "Z"] }
                KeyRow { label: "保存当前对局至棋谱库"; keys: ["Ctrl", "S"] }
                KeyRow { label: "AI 支招 + Top-5 热力"; keys: ["H"] }
                KeyRow { label: "复盘步进 / 首末手"; keys: ["← →", "Home/End"] }
                KeyRow { label: "键盘精准落子"; keys: ["方向键", "Enter"] }
            }
        }

        Rectangle { Layout.fillWidth: true; height: 1; color: ink.hair }

        RowLayout {
            Layout.fillWidth: true
            OpalText { Layout.fillWidth: true; size: 12; color: ink.secondary; text: "在棋盘或棋谱列表右键点击可呼出原生毛玻璃快捷菜单" }
            OpalButton { text: "前往外观设置"; quiet: true; tone: ink.link; onClicked: { sheet.close(); desk.settingsAt(0) } }
            OpalButton { text: "完成"; primary: true; onClicked: sheet.close() }
        }
    }
}
