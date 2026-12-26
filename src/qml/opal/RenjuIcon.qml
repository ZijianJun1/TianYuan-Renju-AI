import QtQuick
import QtQuick.Shapes

Item {
    id: icon
    property string name: ""
    property color tone: ink.title
    property int size: 18
    property real weight: 1.72
    property bool filled: false
    implicitWidth: size
    implicitHeight: size

    Shape {
        anchors.centerIn: parent
        width: 24; height: 24
        scale: Math.min(icon.width, icon.height) / 24
        ShapePath {
            strokeWidth: icon.weight
            strokeColor: icon.tone
            fillColor: icon.filled ? Qt.alpha(icon.tone, 0.16) : "transparent"
            joinStyle: ShapePath.RoundJoin
            capStyle: ShapePath.RoundCap
            PathSvg {
                path: {
                    switch (icon.name) {
                    case "board":     return "M4 4h16v16H4ZM9.3 4v16M14.7 4v16M4 9.3h16M4 14.7h16"
                    case "arena":     return "M5 5h14v14H5ZM12 5v14M5 12h14M12 10.4a1.6 1.6 0 1 0 .1 0"
                    case "library":   return "M4 5q0-2 2-2h5q2 0 2 2v15q-1-1-3-1H6q-2 0-2 1ZM20 5q0-2-2-2h-5q-2 0-2 2v15q1-1 3-1h4q2 0 2 1Z"
                    case "lab":       return "M9 3h6M10 3v5.5L5.2 17.5Q4.4 19.5 6.5 20h11q2.1-.5 1.3-2.5L14 8.5V3M7.5 14h9"
                    case "academy":   return "M2 9l10-5 10 5-10 5ZM6 11v5.5q6 3 12 0V11M21 10v6"
                    case "settings":  return "M3 6h10m5 0h3M3 12h3m5 0h10M3 18h10m5 0h3M18 6a2.5 2.5 0 1 0 0 .1M11 12a2.5 2.5 0 1 0 0 .1M18 18a2.5 2.5 0 1 0 0 .1"
                    case "rail":      return "M2 7q0-3 3-3h14q3 0 3 3v10q0 3-3 3H5q-3 0-3-3ZM9 4v16M5 8h1M5 11h1"
                    case "inspector": return "M2 7q0-3 3-3h14q3 0 3 3v10q0 3-3 3H5q-3 0-3-3ZM15 4v16M18 8h1M18 11h1"
                    case "back":      return "M15 5l-7 7 7 7"
                    case "forward":   return "M9 5l7 7-7 7"
                    case "palette":   return "M12 3a9 9 0 1 0 0 18q2 0 2-1.8 0-1.4-.9-2.2-.8-.8.2-1.8.8-.8 2.2-.8H17a4 4 0 0 0 4-4.2A8.5 8.5 0 0 0 12 3ZM7.5 11a1 1 0 1 0 .1 0M10.5 7.8a1 1 0 1 0 .1 0M14.8 8.2a1 1 0 1 0 .1 0"
                    case "cpu":       return "M7 7h10v10H7ZM9 3v4M15 3v4M9 17v4M15 17v4M3 9h4M3 15h4M17 9h4M17 15h4"
                    case "info":      return "M12 3a9 9 0 1 0 .1 0M12 11v5M12 8h.01"
                    case "sun":       return "M12 8a4 4 0 1 0 .1 0M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"
                    case "moon":      return "M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5Z"
                    case "search":    return "M17.5 10A7.5 7.5 0 1 1 2.5 10a7.5 7.5 0 0 1 15 0M15.5 15.5l6 6"
                    case "keyboard":  return "M3 7q0-2 2-2h14q2 0 2 2v10q0 2-2 2H5q-2 0-2-2ZM6 9h2m3 0h2m3 0h2M6 12h2m3 0h2m3 0h2M7 15h10"
                    case "sound":     return "M4 9.5h4l5-4v13l-5-4H4ZM16.5 8.5a4.8 4.8 0 0 1 0 7M19 6a8.2 8.2 0 0 1 0 12"
                    case "mute":      return "M4 9.5h4l5-4v13l-5-4H4ZM16 9l5 6M21 9l-5 6"
                    case "undo":      return "M9 7L4 12l5 5M5 12h9a5 5 0 1 1 0 10h-2"
                    case "refresh":   return "M20 11a8 8 0 1 0-2 5.3M20 5v6h-6"
                    case "sparkles":  return "M12 3q-.6 7.5-7 8.5 6.4 1 7 8.5.6-7.5 7-8.5-6.4-1-7-8.5ZM19 3v4m-2-2h4"
                    case "flag":      return "M5 3v18M5 4h11l-2.5 4.5L16 13H5"
                    case "handshake": return "M4 12l4-4 4 3 4-3 4 4M7 15l3 3q2 1.5 4 0l3-3"
                    case "save":      return "M5 4q0-1 1-1h10l4 4v12q0 1-1 1H6q-1 0-1-1ZM8 3v5h7V3M8 14h8v6H8Z"
                    case "import":    return "M3 15v3q0 2 2 2h14q2 0 2-2v-3M12 3v11m-4-4 4 4 4-4"
                    case "export":    return "M3 15v3q0 2 2 2h14q2 0 2-2v-3M12 14V3m-4 4 4-4 4 4"
                    case "image":     return "M3 6q0-2 2-2h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2ZM3 16l5-5 4 4 3-3 6 5M15 8.5a1.5 1.5 0 1 0 .1 0"
                    case "play":      return "M6 4l14 8-14 8Z"
                    case "pause":     return "M7 4h3v16H7ZM14 4h3v16h-3Z"
                    case "step":      return "M5 4l10 8-10 8ZM18 4v16"
                    case "first":     return "M6 5v14M18 5l-9 7 9 7Z"
                    case "prev":      return "M15 5l-7 7 7 7"
                    case "next":      return "M9 5l7 7-7 7"
                    case "last":      return "M18 5v14M6 5l9 7-9 7Z"
                    case "copy":      return "M9 9h11v11H9ZM5 15H4V4h11v1"
                    case "star":      return "M12 2l3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.7 5.8 21 7 14.2 2 9.3l6.9-1Z"
                    case "trash":     return "M4 6h16M9 6V4h6v2M6 6l1 14h10l1-14M10 10v6M14 10v6"
                    case "focus":     return "M4 9V5q0-1 1-1h4M20 9V5q0-1-1-1h-4M4 15v4q0 1 1 1h4M20 15v4q0 1-1 1h-4"
                    case "shield":    return "M12 3l8 3v6q0 6-8 9-8-3-8-9V6ZM9.5 12l2 2 3.5-4"
                    case "bolt":      return "M13 2L4 14h7l-1 8 10-12h-7Z"
                    case "radar":     return "M12 12m-8 0a8 8 0 1 0 16 0a8 8 0 1 0-16 0M12 12l5-5M12 12a3 3 0 1 0 .1 0"
                    case "branch":    return "M6 4v16M6 12q0-4 6-4h4M16 5a2 2 0 1 0 .1 0M6 4a2 2 0 1 0 .1 0M6 20a2 2 0 1 0 .1 0"
                    case "clock":     return "M12 3a9 9 0 1 0 .1 0M12 7v5l3.5 2"
                    case "close":     return "M5 5l14 14M5 19L19 5"
                    case "minus":     return "M4 12h16"
                    case "add":       return "M4 12h16M12 4v16"
                    case "check":     return "M4 12l5.5 5.5L20 6"
                    case "down":      return "M5 9l7 7 7-7"
                    case "up":        return "M5 14l7-7 7 7"
                    default:          return ""
                    }
                }
            }
        }
    }
}
