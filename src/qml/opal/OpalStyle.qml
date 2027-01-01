import QtQuick

QtObject {
    id: style

    readonly property string sceneTheme: (typeof app !== "undefined" && app && app.options && app.options.sceneTheme)
        ? app.options.sceneTheme : "opal"

    // Monochrome day/night clock (only ticks when monochrome + auto -> 0ms cost in default Opal)
    property bool _monoNight: {
        const h = new Date().getHours()
        return h < 6 || h >= 19
    }
    property Timer _clockTimer: Timer {
        interval: 60000
        repeat: true
        running: style.sceneTheme === "monochrome" && app.options.mode === "auto"
        onTriggered: {
            const h = new Date().getHours()
            style._monoNight = (h < 6 || h >= 19)
        }
    }

    readonly property bool dark: {
        const m = app.options.mode
        if (m === "dark") return true
        if (m === "light") return false
        if (sceneTheme === "starsea") return true
        if (sceneTheme === "sakura") return false
        if (sceneTheme === "monochrome") return _monoNight
        return Qt.styleHints.colorScheme === Qt.Dark
    }
    readonly property bool reduced: !!app.options.reduce
    readonly property bool opaque: !!app.options.opaque

    readonly property string themeLabel: {
        if (sceneTheme === "starsea") return "星海 · 原生"
        if (sceneTheme === "sakura") return "晴空樱花"
        if (sceneTheme === "monochrome") return dark ? "素简 · 暮夜" : "素简 · 白昼"
        return "欧泊 · 极简白"
    }

    // Surfaces & elevation hierarchy harmonized across all 4 flagship themes with silky dark/light & theme transitions!
    property color surface: {
        if (sceneTheme === "starsea") return dark ? "#0b1120" : "#eef4ff"
        if (sceneTheme === "sakura") return dark ? "#1b1218" : "#fff5f8"
        if (sceneTheme === "monochrome") return dark ? "#101012" : "#f4f4f6"
        return dark ? "#18181b" : "#f7f8fc"
    }
    Behavior on surface { enabled: !style.reduced; ColorAnimation { duration: 300; easing.type: Easing.InOutCubic } }
    property color base: {
        if (sceneTheme === "starsea") return dark ? "#10192e" : "#f8fbff"
        if (sceneTheme === "sakura") return dark ? "#241820" : "#fffafc"
        if (sceneTheme === "monochrome") return dark ? "#17171a" : "#fafafa"
        return dark ? "#222227" : "#ffffff"
    }
    Behavior on base { enabled: !style.reduced; ColorAnimation { duration: 300; easing.type: Easing.InOutCubic } }
    property color card: {
        if (sceneTheme === "starsea") return dark ? "#14203a" : "#ffffff"
        if (sceneTheme === "sakura") return dark ? "#291c25" : "#ffffff"
        if (sceneTheme === "monochrome") return dark ? "#1c1c20" : "#ffffff"
        return dark ? "#232329" : "#ffffff"
    }
    Behavior on card { enabled: !style.reduced; ColorAnimation { duration: 300; easing.type: Easing.InOutCubic } }
    property color elevated: {
        if (sceneTheme === "starsea") return dark ? "#1b2a4a" : "#ffffff"
        if (sceneTheme === "sakura") return dark ? "#33222e" : "#ffffff"
        if (sceneTheme === "monochrome") return dark ? "#242429" : "#ffffff"
        return dark ? "#2c2c33" : "#ffffff"
    }
    Behavior on elevated { enabled: !style.reduced; ColorAnimation { duration: 300; easing.type: Easing.InOutCubic } }
    property color glassTint: {
        if (sceneTheme === "starsea") return dark ? "#121f3a" : "#ecf3ff"
        if (sceneTheme === "sakura") return dark ? "#271822" : "#fff0f5"
        if (sceneTheme === "monochrome") return dark ? "#19191d" : "#f3f3f5"
        return dark ? "#23242b" : "#f6f8fd"
    }
    Behavior on glassTint { enabled: !style.reduced; ColorAnimation { duration: 300; easing.type: Easing.InOutCubic } }
    property color title: {
        if (sceneTheme === "starsea") return dark ? "#f1f6ff" : "#13203b"
        if (sceneTheme === "sakura") return dark ? "#fff2f7" : "#2c1622"
        if (sceneTheme === "monochrome") return dark ? "#f4f4f6" : "#141416"
        return dark ? "#f5f5f7" : "#1d1d1f"
    }
    Behavior on title { enabled: !style.reduced; ColorAnimation { duration: 260; easing.type: Easing.InOutCubic } }
    property color secondary: {
        if (sceneTheme === "starsea") return dark ? "#9ab0d6" : "#4a5f88"
        if (sceneTheme === "sakura") return dark ? "#c9a4b7" : "#785366"
        if (sceneTheme === "monochrome") return dark ? "#a1a1aa" : "#5a5a62"
        return dark ? "#a8a8b3" : "#63636c"
    }
    Behavior on secondary { enabled: !style.reduced; ColorAnimation { duration: 260; easing.type: Easing.InOutCubic } }
    property color muted: {
        if (sceneTheme === "starsea") return dark ? "#6f86b0" : "#6d80a6"
        if (sceneTheme === "sakura") return dark ? "#9c788b" : "#9c7286"
        if (sceneTheme === "monochrome") return dark ? "#767680" : "#80808a"
        return dark ? "#7a7a88" : "#868694"
    }
    Behavior on muted { enabled: !style.reduced; ColorAnimation { duration: 260; easing.type: Easing.InOutCubic } }
    property color hair: {
        if (sceneTheme === "starsea") return dark ? "#288cb8ff" : "#1b1c488a"
        if (sceneTheme === "sakura") return dark ? "#2aff9ec2" : "#20d65c8c"
        if (sceneTheme === "monochrome") return dark ? "#22ffffff" : "#18141418"
        return dark ? "#22ffffff" : "#160c1425"
    }
    Behavior on hair { enabled: !style.reduced; ColorAnimation { duration: 260; easing.type: Easing.InOutCubic } }
    property color wash: {
        if (sceneTheme === "starsea") return dark ? "#187cb2ff" : "#0e1d4c96"
        if (sceneTheme === "sakura") return dark ? "#18ff96bc" : "#0ec44b7a"
        if (sceneTheme === "monochrome") return dark ? "#14ffffff" : "#0b141418"
        return dark ? "#14ffffff" : "#0b0c1426"
    }
    Behavior on wash { enabled: !style.reduced; ColorAnimation { duration: 260; easing.type: Easing.InOutCubic } }
    readonly property color hover: {
        if (sceneTheme === "starsea") return dark ? "#287cb2ff" : "#1620529e"
        if (sceneTheme === "sakura") return dark ? "#26ff96bc" : "#16c44b7a"
        if (sceneTheme === "monochrome") return dark ? "#22ffffff" : "#12141418"
        return dark ? "#22ffffff" : "#120e172c"
    }
    readonly property color border: {
        if (sceneTheme === "starsea") return dark ? "#409ac4ff" : "#241d4a8c"
        if (sceneTheme === "sakura") return dark ? "#3cff9ec2" : "#2cd65c8c"
        if (sceneTheme === "monochrome") return dark ? "#34ffffff" : "#22141418"
        return dark ? "#34ffffff" : "#1c101624"
    }
    readonly property color rimLight: dark ? "#28ffffff" : "#96ffffff"
    readonly property color shadow: dark ? "#58000000" : "#160b162c"

    readonly property color ambientPrimary: {
        if (sceneTheme === "starsea") return dark ? "#4ea8ff" : "#3a86ff"
        if (sceneTheme === "sakura") return dark ? "#ff6da6" : "#ff85b3"
        if (sceneTheme === "monochrome") return dark ? "#7e8290" : "#8c909c"
        return accent
    }
    readonly property color ambientSecondary: {
        if (sceneTheme === "starsea") return dark ? "#7c6bff" : "#7cb8ff"
        if (sceneTheme === "sakura") return dark ? "#8e66ff" : "#8fd3ff"
        if (sceneTheme === "monochrome") return dark ? "#525560" : "#b8bcc8"
        return dark ? "#7d7aff" : "#a7b8ff"
    }

    readonly property color accent: {
        const swatches = {
            blue:     ["#007aff", "#3898ff"],
            indigo:   ["#5856d6", "#8380ff"],
            amber:    ["#c97a00", "#f5a623"],
            teal:     ["#00897b", "#32c5b8"],
            rose:     ["#d62d6c", "#ff5c94"],
            graphite: ["#2d3038", "#b8bcc8"]
        }
        return (swatches[app.options.accent] || swatches.blue)[dark ? 1 : 0]
    }
    readonly property color link: {
        if (app.options.accent === "graphite") return dark ? "#d8dbe4" : "#262830"
        return dark ? Qt.lighter(accent, 1.42) : Qt.darker(accent, 1.24)
    }
    readonly property color action: {
        if (app.options.accent === "graphite") return dark ? "#4a4d58" : "#2c2e36"
        return dark && app.options.accent === "teal" ? "#006d65" : Qt.darker(accent, dark ? 1.30 : 1.12)
    }
    readonly property color selected: Qt.alpha(accent, dark ? 0.26 : 0.13)
    readonly property color good: dark ? "#30d158" : "#1e7e34"
    readonly property color warn: dark ? "#ffb340" : "#b25000"
    readonly property color bad: dark ? "#ff6961" : "#c62828"

    // Native Apple macOS typography (PingFang SC + SF Pro Display; single family avoids Qt 6.9 DirectWrite stall)
    readonly property string face: (typeof app !== "undefined" && app && app.uiFont) ? app.uiFont : "PingFang SC"
    readonly property string monoFace: face

    // SwiftUI-calibrated restrained Apple HIG spring physics tokens (exact HoshiToolbox Dec 25 values)
    readonly property real springSnappy: 7.4
    readonly property real dampingSnappy: 0.72
    readonly property real springJelly: 6.8
    readonly property real dampingJelly: 0.64
    readonly property real springSmooth: 6.0
    readonly property real dampingSmooth: 0.78
    readonly property var appleBezier: [0.22, 1.0, 0.36, 1.0, 1.0, 1.0]

    function duration(t) { return reduced ? 0 : t }
}
