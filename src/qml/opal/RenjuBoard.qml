import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: stage
    property var state: app.boardState
    property string boardTheme: app.options.boardTheme || "kaya"
    property bool showNums: !!app.options.showMoveNums
    property bool showForbidden: !!app.options.showForbidden
    property bool showHeatmap: !!app.options.showHeatmap

    property int hoverR: -1
    property int hoverC: -1
    property int kbR: 7
    property int kbC: 7
    property var hoverForbiddenDetail: ({ type: 0, name: "", coord: "", segments: [] })
    property var hoverCandPv: []
    property var hoverCandInfo: null

    // Latest stone drop spring state
    property int animR: -1
    property int animC: -1
    property int animColor: 0
    property real dropScale: 1.0
    property real rippleScale: 0.4
    property real rippleOpacity: 0.0

    readonly property real pad: Math.max(22, Math.round(width * 0.062))
    readonly property real cell: (width - pad * 2) / 14.0
    readonly property real stoneR: cell * 0.445
    readonly property string colsStr: "ABCDEFGHIJKLMNO"

    // Pure-GPU zero-latency hover target coordinates
    readonly property int ghostR: hoverR >= 0 ? hoverR : (activeFocus ? kbR : -1)
    readonly property int ghostC: hoverC >= 0 ? hoverC : (activeFocus ? kbC : -1)
    readonly property bool hasHoverForb: !!(hoverForbiddenDetail && hoverForbiddenDetail.type > 0 && hoverR >= 0)
    readonly property bool hasHoverPv: !!(hoverCandPv && hoverCandPv.length > 1 && hoverR >= 0)
    readonly property bool canPlaceGhost: ghostR >= 0 && ghostC >= 0
                                       && !!state && !state.gameOver && !state.aiThinking
                                       && !!state.grid && state.grid[ghostR * 15 + ghostC] === 0
                                       && !hasHoverForb && !hasHoverPv
    readonly property bool isBlackGhost: state ? ((state.protocolPhase === "rif_offer5") ? true : (state.turn === 1)) : true

    focus: true
    activeFocusOnTab: true

    function themeColors() {
        switch (boardTheme) {
        case "walnut":
            return {
                g0: "#8d6342", g1: "#754f33", g2: "#5d3d25",
                grain: "rgba(38, 22, 11, 0.12)", line: "#2b190d", border: "#201208",
                coord: "#ead8c3", star: "#231309", frame: "#4a301d"
            }
        case "jade":
            return {
                g0: "#d4e6de", g1: "#bed7cc", g2: "#a8c6b9",
                grain: "rgba(50, 92, 78, 0.065)", line: "#2d4c42", border: "#1f3830",
                coord: "#2d4c42", star: "#1f3830", frame: "#8eaf9f"
            }
        case "graphite":
            return {
                g0: "#2e313b", g1: "#252831", g2: "#1d1f27",
                grain: "rgba(255, 255, 255, 0.025)", line: "#6c7285", border: "#8c93a8",
                coord: "#9ea5b8", star: "#b8bfd4", frame: "#3b3f4c"
            }
        default: // kaya
            return {
                g0: "#e8c574", g1: "#d9ac52", g2: "#c59337",
                grain: "rgba(116, 68, 12, 0.072)", line: "#3a250b", border: "#261705",
                coord: "#3a250b", star: "#261705", frame: "#a67626"
            }
        }
    }

    // Atomic hover update -> NEVER triggers any Canvas repaint!
    function setHoverCell(r, c) {
        if (r === hoverR && c === hoverC) return
        hoverR = r
        hoverC = c
        refreshHoverMeta()
    }

    function refreshHoverMeta() {
        let nextForb = { type: 0, name: "", coord: "", segments: [] }
        let nextPv = []
        let nextInfo = null
        if (hoverR >= 0 && hoverC >= 0 && state && !state.gameOver) {
            if (showHeatmap && state.aiCandidates && state.aiCandidates.length > 0) {
                const cands = state.aiCandidates
                for (let i = 0; i < cands.length; i++) {
                    const cnd = cands[i]
                    if (cnd.r === hoverR && cnd.c === hoverC) {
                        nextInfo = cnd
                        if (cnd.pv && cnd.pv.length > 1) nextPv = cnd.pv
                        break
                    }
                }
            }
            if (state.renjuForbidden && state.grid && state.grid[hoverR * 15 + hoverC] === 0) {
                const fm = state.forbiddenMap
                if (fm && fm[hoverR * 15 + hoverC] > 0) {
                    nextForb = app.getForbiddenDetail(hoverR, hoverC)
                }
            }
        }
        hoverCandInfo = nextInfo
        hoverCandPv = nextPv
        hoverForbiddenDetail = nextForb
    }

    // Single proven Canvas.FramebufferObject (ZERO white flash on theme change, ZERO hover repaints!)
    onStateChanged:         { refreshHoverMeta(); boardCanvas.requestPaint() }
    onBoardThemeChanged:    boardCanvas.requestPaint()
    onShowNumsChanged:      boardCanvas.requestPaint()
    onShowForbiddenChanged: boardCanvas.requestPaint()
    onShowHeatmapChanged:   { refreshHoverMeta(); boardCanvas.requestPaint() }
    onWidthChanged:         boardCanvas.requestPaint()
    onHeightChanged:        boardCanvas.requestPaint()

    Connections {
        target: app
        function onStonePlacedFx(r, c, color, stepNum) {
            stage.animR = r
            stage.animC = c
            stage.animColor = color
            if (!ink.reduced) {
                dropAnim.restart()
                rippleAnim.restart()
            }
        }
    }

    ParallelAnimation {
        id: dropAnim
        NumberAnimation {
            target: stage; property: "dropScale"; from: 1.14; to: 1.0
            duration: 150; easing.type: Easing.OutBack; easing.overshoot: 1.1
        }
    }

    ParallelAnimation {
        id: rippleAnim
        NumberAnimation { target: stage; property: "rippleScale"; from: 0.65; to: 1.85; duration: 360; easing.type: Easing.OutCubic }
        NumberAnimation { target: stage; property: "rippleOpacity"; from: 0.55; to: 0.0; duration: 360; easing.type: Easing.OutQuad }
    }

    // Grounded macOS ambient table shadow
    Rectangle {
        anchors.fill: parent
        anchors.topMargin: 8; anchors.bottomMargin: -10; anchors.leftMargin: 4; anchors.rightMargin: 4
        radius: 20
        color: ink.dark ? "#78000000" : "#26120c05"
    }

    // Board Outer Bevel Frame
    Rectangle {
        id: boardFrame
        anchors.fill: parent
        radius: 18
        clip: true
        color: stage.themeColors().g1
        border.width: 1.5
        border.color: stage.themeColors().frame

        // =====================================================================
        // STATIC + SEMI-STATIC BOARD CANVAS (Paints ONLY on move / theme / resize — NEVER on hover!)
        // =====================================================================
        Canvas {
            id: boardCanvas
            anchors.fill: parent
            renderTarget: Canvas.FramebufferObject
            renderStrategy: Canvas.Cooperative

            onPaint: {
                const ctx = getContext("2d")
                const W = width, H = height
                if (W < 30 || H < 30) return
                const P = stage.pad
                const C = stage.cell
                const SR = stage.stoneR
                const th = stage.themeColors()
                const st = stage.state

                ctx.clearRect(0, 0, W, H)

                const cr = 18
                ctx.save()
                ctx.beginPath()
                ctx.moveTo(cr, 0)
                ctx.lineTo(W - cr, 0)
                ctx.quadraticCurveTo(W, 0, W, cr)
                ctx.lineTo(W, H - cr)
                ctx.quadraticCurveTo(W, H, W - cr, H)
                ctx.lineTo(cr, H)
                ctx.quadraticCurveTo(0, H, 0, H - cr)
                ctx.lineTo(0, cr)
                ctx.quadraticCurveTo(0, 0, cr, 0)
                ctx.closePath()
                ctx.clip()

                // 1. Artisan Surface & Grain
                const grad = ctx.createLinearGradient(0, 0, W, H)
                grad.addColorStop(0, th.g0)
                grad.addColorStop(0.52, th.g1)
                grad.addColorStop(1, th.g2)
                ctx.fillStyle = grad
                ctx.fillRect(0, 0, W, H)

                ctx.strokeStyle = th.grain
                ctx.lineWidth = 1
                const stepY = Math.max(5, Math.round(W / 72))
                for (let y = 3; y < H; y += stepY) {
                    ctx.beginPath()
                    ctx.moveTo(0, y)
                    ctx.bezierCurveTo(W * 0.32, y + 2.2, W * 0.68, y - 2.2, W, y + 0.8)
                    ctx.stroke()
                }

                // Subtle top specular inner bevel
                ctx.strokeStyle = "rgba(255,255,255,0.22)"
                ctx.lineWidth = 1.5
                ctx.strokeRect(1, 1, W - 2, H - 2)

                // 2. RIF Opening Center Zone Highlight (3x3 / 5x5)
                if (st && st.centerZoneRadius > 0) {
                    const rad = st.centerZoneRadius
                    const x0 = P + (7 - rad) * C - C * 0.36
                    const y0 = P + (7 - rad) * C - C * 0.36
                    const bw = rad * 2 * C + C * 0.72
                    ctx.save()
                    ctx.fillStyle = "rgba(245, 158, 11, 0.10)"
                    ctx.fillRect(x0, y0, bw, bw)
                    ctx.strokeStyle = "rgba(217, 70, 38, 0.72)"
                    ctx.lineWidth = 1.8
                    ctx.setLineDash([5, 4])
                    ctx.strokeRect(x0, y0, bw, bw)
                    ctx.restore()
                }

                // 3. 15x15 Grid Lines
                ctx.strokeStyle = th.line
                ctx.lineWidth = 1.05
                for (let i = 0; i < 15; i++) {
                    const pos = P + i * C
                    ctx.beginPath(); ctx.moveTo(P, pos); ctx.lineTo(P + 14 * C, pos); ctx.stroke()
                    ctx.beginPath(); ctx.moveTo(pos, P); ctx.lineTo(pos, P + 14 * C); ctx.stroke()
                }
                ctx.strokeStyle = th.border
                ctx.lineWidth = 2.0
                ctx.strokeRect(P, P, 14 * C, 14 * C)

                // 4. Coordinates
                ctx.fillStyle = th.coord
                const cFont = Math.max(9, Math.round(C * 0.31))
                ctx.font = "600 " + cFont + "px '" + ink.face + "', sans-serif"
                ctx.textAlign = "center"
                ctx.textBaseline = "middle"
                for (let i = 0; i < 15; i++) {
                    const pos = P + i * C
                    const ch = stage.colsStr.charAt(i)
                    const num = String(15 - i)
                    ctx.fillText(ch, pos, P * 0.42)
                    ctx.fillText(ch, pos, H - P * 0.42)
                    ctx.fillText(num, P * 0.42, pos)
                    ctx.fillText(num, W - P * 0.42, pos)
                }

                // 5. Star Points (天元 & 四星)
                ctx.fillStyle = th.star
                const stars = [[7, 7], [3, 3], [3, 11], [11, 3], [11, 11]]
                const starR = Math.max(2.6, C * 0.095)
                for (let i = 0; i < stars.length; i++) {
                    ctx.beginPath()
                    ctx.arc(P + stars[i][1] * C, P + stars[i][0] * C, starR, 0, Math.PI * 2)
                    ctx.fill()
                }

                if (!st) { ctx.restore(); return }
                const grid = st.grid || []

                // 6. Static Forbidden Marks (×)
                if (stage.showForbidden && st.renjuForbidden && !st.gameOver && st.forbiddenMap) {
                    const fm = st.forbiddenMap
                    const rad = C * 0.21
                    for (let r = 0; r < 15; r++) {
                        for (let c = 0; c < 15; c++) {
                            if (fm[r * 15 + c] > 0 && grid[r * 15 + c] === 0) {
                                const cx = P + c * C, cy = P + r * C
                                ctx.save()
                                ctx.fillStyle = "rgba(220, 38, 38, 0.14)"
                                ctx.beginPath(); ctx.arc(cx, cy, C * 0.31, 0, Math.PI * 2); ctx.fill()
                                ctx.strokeStyle = "#dc2626"
                                ctx.lineWidth = 1.9
                                ctx.lineCap = "round"
                                ctx.beginPath()
                                ctx.moveTo(cx - rad, cy - rad); ctx.lineTo(cx + rad, cy + rad)
                                ctx.moveTo(cx + rad, cy - rad); ctx.lineTo(cx - rad, cy + rad)
                                ctx.stroke()
                                ctx.restore()
                            }
                        }
                    }
                }

                // 7. AI Top-5 Heatmap Bubbles (with Policy Prior outer arc)
                if (stage.showHeatmap && st.aiCandidates && st.aiCandidates.length > 0 && !st.gameOver) {
                    const cands = st.aiCandidates
                    for (let i = 0; i < cands.length; i++) {
                        const cd = cands[i]
                        if (grid[cd.r * 15 + cd.c] !== 0) continue
                        const cx = P + cd.c * C, cy = P + cd.r * C
                        const isTop = (i === 0)
                        const prior = Math.max(0.0, Math.min(1.0, cd.policyPrior || 0.0))
                        ctx.save()
                        ctx.fillStyle = isTop ? "rgba(16, 185, 129, 0.34)" : "rgba(14, 165, 233, 0.20)"
                        ctx.strokeStyle = isTop ? "#059669" : "#0284c7"
                        ctx.lineWidth = isTop ? 2.0 : 1.3
                        ctx.beginPath(); ctx.arc(cx, cy, C * 0.35, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
                        if (prior >= 0.05) {
                            ctx.strokeStyle = isTop ? "#10b981" : "#38bdf8"
                            ctx.lineWidth = 2.4
                            ctx.beginPath()
                            ctx.arc(cx, cy, C * 0.41, -Math.PI * 0.5, -Math.PI * 0.5 + prior * Math.PI * 2)
                            ctx.stroke()
                        }
                        ctx.fillStyle = (stage.boardTheme === "graphite" || stage.boardTheme === "walnut") ? "#f5f5f7" : "#062c1f"
                        ctx.font = "700 " + Math.max(8, Math.round(C * 0.25)) + "px '" + ink.face + "', sans-serif"
                        ctx.fillText(Math.round(cd.winProb * 100) + "%", cx, cy + 0.5)
                        ctx.restore()
                    }
                }

                // 8. Hint Move Highlight Ring
                if (st.hintMove && !st.gameOver && grid[st.hintMove.r * 15 + st.hintMove.c] === 0) {
                    const cx = P + st.hintMove.c * C, cy = P + st.hintMove.r * C
                    ctx.save()
                    ctx.strokeStyle = "#10b981"
                    ctx.lineWidth = 2.6
                    ctx.setLineDash([4, 3])
                    ctx.beginPath(); ctx.arc(cx, cy, C * 0.43, 0, Math.PI * 2); ctx.stroke()
                    ctx.restore()
                }

                // 9. RIF Fifth-Move Candidates (5A / 5B)
                if (st.fifthCandidates && st.fifthCandidates.length > 0) {
                    for (let i = 0; i < st.fifthCandidates.length; i++) {
                        const pt = st.fifthCandidates[i]
                        const cx = P + pt.c * C, cy = P + pt.r * C
                        ctx.save()
                        ctx.fillStyle = "rgba(24, 24, 27, 0.88)"
                        ctx.strokeStyle = "#f5a623"
                        ctx.lineWidth = 2.4
                        ctx.beginPath(); ctx.arc(cx, cy, C * 0.41, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
                        ctx.fillStyle = "#fbbf24"
                        ctx.font = "700 " + Math.max(10, Math.round(C * 0.31)) + "px '" + ink.face + "', sans-serif"
                        ctx.fillText(i === 0 ? "5A" : "5B", cx, cy + 0.5)
                        ctx.restore()
                    }
                }

                // 10. Realistic Clamshell & Slate Stones
                const stones = st.stones || []
                const clsColors = ["", "#00c7be", "#30d158", "#ffd60a", "#ff9f0a", "#ff453a"]
                for (let i = 0; i < stones.length; i++) {
                    const m = stones[i]
                    const cx = P + m.c * C, cy = P + m.r * C
                    const isLast = (i === stones.length - 1)

                    ctx.save()
                    ctx.fillStyle = "rgba(0, 0, 0, 0.30)"
                    ctx.beginPath()
                    ctx.ellipse(cx + C * 0.055, cy + C * 0.075, SR * 0.99, SR * 0.95, 0, 0, Math.PI * 2)
                    ctx.fill()
                    ctx.restore()

                    ctx.save()
                    const sg = ctx.createRadialGradient(cx - SR * 0.32, cy - SR * 0.32, SR * 0.06, cx, cy, SR)
                    if (m.color === 1) {
                        sg.addColorStop(0, "#646c7a")
                        sg.addColorStop(0.28, "#262a33")
                        sg.addColorStop(0.75, "#0e1015")
                        sg.addColorStop(1, "#050608")
                    } else {
                        sg.addColorStop(0, "#ffffff")
                        sg.addColorStop(0.55, "#f3f2ee")
                        sg.addColorStop(0.86, "#d7d5ce")
                        sg.addColorStop(1, "#b4b1a9")
                    }
                    ctx.fillStyle = sg
                    ctx.beginPath(); ctx.arc(cx, cy, SR, 0, Math.PI * 2); ctx.fill()

                    ctx.strokeStyle = m.color === 1 ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.14)"
                    ctx.lineWidth = 0.8
                    ctx.stroke()
                    ctx.restore()

                    if (m.isBranch) {
                        ctx.save()
                        ctx.strokeStyle = "#32c5b8"
                        ctx.lineWidth = 2.0
                        ctx.beginPath(); ctx.arc(cx, cy, SR * 0.86, 0, Math.PI * 2); ctx.stroke()
                        ctx.restore()
                    }

                    if (stage.showNums) {
                        ctx.fillStyle = m.color === 1 ? "#f2f4f8" : "#1a1c22"
                        ctx.font = "700 " + Math.max(9, Math.round(C * 0.30)) + "px '" + ink.face + "', sans-serif"
                        ctx.fillText(String(m.step), cx, cy + 0.6)
                    }

                    if (isLast) {
                        ctx.save()
                        ctx.strokeStyle = m.isBranch ? "#32c5b8" : (m.color === 1 ? "#fbbf24" : "#e11d48")
                        ctx.lineWidth = 2.2
                        ctx.beginPath(); ctx.arc(cx, cy, SR * 0.77, 0, Math.PI * 2); ctx.stroke()
                        ctx.restore()
                    }

                    if (m.classification >= 1 && m.classification !== 2 && clsColors[m.classification]) {
                        ctx.save()
                        ctx.fillStyle = clsColors[m.classification]
                        ctx.strokeStyle = "#18181b"
                        ctx.lineWidth = 1.2
                        ctx.beginPath()
                        ctx.arc(cx + SR * 0.66, cy - SR * 0.66, Math.max(3.2, C * 0.11), 0, Math.PI * 2)
                        ctx.fill(); ctx.stroke()
                        ctx.restore()
                    }
                }

                // 11. Winning Line Luminous Glow
                if (st.winLine && st.winLine.length >= 2) {
                    const p0 = st.winLine[0]
                    const p1 = st.winLine[st.winLine.length - 1]
                    ctx.save()
                    ctx.strokeStyle = "rgba(16, 185, 129, 0.38)"
                    ctx.lineWidth = Math.max(8, C * 0.28)
                    ctx.lineCap = "round"
                    ctx.beginPath()
                    ctx.moveTo(P + p0.c * C, P + p0.r * C)
                    ctx.lineTo(P + p1.c * C, P + p1.r * C)
                    ctx.stroke()

                    ctx.strokeStyle = "#34d399"
                    ctx.lineWidth = Math.max(3.5, C * 0.12)
                    ctx.beginPath()
                    ctx.moveTo(P + p0.c * C, P + p0.r * C)
                    ctx.lineTo(P + p1.c * C, P + p1.r * C)
                    ctx.stroke()
                    ctx.restore()
                }
                ctx.restore()
            }
        }

        // =====================================================================
        // LAYER 3: PURE-GPU ZERO-LATENCY HOVER OVERLAYS (0ms Canvas Repaint!)
        // =====================================================================

        // 3A. Forbidden Threat X-Ray Lines (pure GPU rotated capsules!)
        Repeater {
            model: stage.hasHoverForb ? (stage.hoverForbiddenDetail.segments || []) : []
            delegate: Rectangle {
                required property var modelData
                readonly property real x1: stage.pad + modelData.c1 * stage.cell
                readonly property real y1: stage.pad + modelData.r1 * stage.cell
                readonly property real x2: stage.pad + modelData.c2 * stage.cell
                readonly property real y2: stage.pad + modelData.r2 * stage.cell
                readonly property real dx: x2 - x1
                readonly property real dy: y2 - y1
                readonly property real segLen: Math.hypot(dx, dy)
                readonly property real thick: Math.max(4, stage.cell * 0.14)
                x: x1 - thick / 2
                y: y1 - thick / 2
                width: segLen + thick
                height: thick
                radius: thick / 2
                color: "#c8ef4444"
                z: 2
                transform: Rotation {
                    origin.x: thick / 2
                    origin.y: thick / 2
                    angle: Math.atan2(dy, dx) * 180 / Math.PI
                }
            }
        }

        // 3B. Forbidden Hover Accent Ring
        Rectangle {
            visible: stage.hasHoverForb
            z: 3
            width: stage.cell * 0.78
            height: width
            radius: width / 2
            x: stage.pad + stage.hoverC * stage.cell - width / 2
            y: stage.pad + stage.hoverR * stage.cell - height / 2
            color: "#38ef4444"
            border.width: 2.2
            border.color: "#ef4444"
        }

        // 3C. AI Candidate Hover Ring & PV Ghost Sequence (1 -> 2 -> 3 -> 4...)
        Rectangle {
            visible: !!stage.hoverCandInfo && !stage.hasHoverForb && stage.hoverR >= 0
            z: 3
            width: stage.cell * 0.78
            height: width
            radius: width / 2
            x: stage.pad + stage.hoverC * stage.cell - width / 2
            y: stage.pad + stage.hoverR * stage.cell - height / 2
            color: "#340a84ff"
            border.width: 2.2
            border.color: "#0a84ff"
        }

        Repeater {
            model: stage.hasHoverPv ? stage.hoverCandPv : []
            delegate: Rectangle {
                required property var modelData
                required property int index
                readonly property bool occ: !!(stage.state && stage.state.grid && stage.state.grid[modelData.r * 15 + modelData.c] !== 0)
                readonly property int pvCol: stage.state ? (((stage.state.turn === 1) ? (index % 2 === 0 ? 1 : 2) : (index % 2 === 0 ? 2 : 1))) : 1
                visible: !occ
                z: 3
                width: stage.stoneR * 1.72
                height: width
                radius: width / 2
                x: stage.pad + modelData.c * stage.cell - width / 2
                y: stage.pad + modelData.r * stage.cell - height / 2
                opacity: Math.max(0.38, 0.86 - index * 0.08)
                color: pvCol === 1 ? "#14161d" : "#f8f9fa"
                border.width: 1.6
                border.color: "#0a84ff"
                OpalText {
                    anchors.centerIn: parent
                    text: String(index + 1)
                    size: Math.max(9, Math.round(stage.cell * 0.28))
                    font.weight: Font.Bold
                    color: pvCol === 1 ? "#60a5fa" : "#0066cc"
                }
            }
        }

        // 3D. Zero-Latency Pure-GPU Translucent Ghost Preview Stone (tracks cursor 1:1 on VSync!)
        Item {
            id: ghostStone
            visible: stage.canPlaceGhost
            z: 3
            width: stage.stoneR * 1.94
            height: width
            x: stage.pad + stage.ghostC * stage.cell - width / 2
            y: stage.pad + stage.ghostR * stage.cell - height / 2

            // Crisp translucent 3D stone body
            Rectangle {
                anchors.fill: parent
                radius: width / 2
                opacity: stage.isBlackGhost ? 0.56 : 0.68
                gradient: Gradient {
                    GradientStop { position: 0.0; color: stage.isBlackGhost ? "#49505e" : "#ffffff" }
                    GradientStop { position: 0.55; color: stage.isBlackGhost ? "#171a22" : "#ecebe6" }
                    GradientStop { position: 1.0; color: stage.isBlackGhost ? "#07080b" : "#c7c4bc" }
                }
                border.width: 1.4
                border.color: stage.isBlackGhost ? "#88ffffff" : "#6618181b"
            }

            // Delicate precision center alignment pinpoint
            Rectangle {
                anchors.centerIn: parent
                width: 4; height: 4; radius: 2
                color: stage.isBlackGhost ? "#99fbbf24" : "#800a84ff"
            }
        }

        // GPU Ripple Ring on Stone Drop
        Rectangle {
            visible: stage.rippleOpacity > 0.01 && stage.animR >= 0
            z: 4
            x: stage.pad + stage.animC * stage.cell - width / 2
            y: stage.pad + stage.animR * stage.cell - height / 2
            width: stage.stoneR * 2
            height: stage.stoneR * 2
            radius: width / 2
            color: "transparent"
            border.width: 2
            border.color: stage.animColor === 1 ? "#f5a623" : "#0a84ff"
            opacity: stage.rippleOpacity
            scale: stage.rippleScale
        }

        // Hover AI Candidate Policy Prior + Winrate Frosted Pill
        Rectangle {
            visible: !!stage.hoverCandInfo && !stage.hasHoverForb && stage.hoverR >= 0
            z: 5
            readonly property real anchorX: stage.pad + stage.hoverC * stage.cell
            readonly property real anchorY: stage.pad + stage.hoverR * stage.cell
            width: candRow.implicitWidth + 18
            height: 26
            radius: 13
            x: Math.max(8, Math.min(parent.width - width - 8, anchorX - width / 2))
            y: anchorY > 48 ? (anchorY - stage.stoneR - 32) : (anchorY + stage.stoneR + 10)
            color: ink.dark ? "#e0161c26" : "#f0ffffff"
            border.width: 1
            border.color: Qt.alpha(ink.accent, 0.55)
            RowLayout {
                id: candRow
                anchors.centerIn: parent
                spacing: 5
                Rectangle { width: 7; height: 7; radius: 4; color: ink.good }
                OpalText {
                    text: stage.hoverCandInfo
                          ? (stage.hoverCandInfo.coord + " · 胜率 " + Math.round(stage.hoverCandInfo.winProb * 100) + "% · 策略 " + Math.round((stage.hoverCandInfo.policyPrior || 0) * 100) + "%" + (stage.hoverCandInfo.threatOwn !== undefined ? (" · 势能 " + Math.round(stage.hoverCandInfo.threatOwn * 100) + "%") : ""))
                          : ""
                    size: 11
                    mono: true
                    color: ink.title
                    font.weight: Font.DemiBold
                }
            }
        }

        // Hover Forbidden Explanation Frosted Pill
        Rectangle {
            visible: stage.hasHoverForb
            z: 5
            readonly property real anchorX: stage.pad + stage.hoverC * stage.cell
            readonly property real anchorY: stage.pad + stage.hoverR * stage.cell
            width: forbRow.implicitWidth + 18
            height: 26
            radius: 13
            x: Math.max(8, Math.min(parent.width - width - 8, anchorX - width / 2))
            y: anchorY > 48 ? (anchorY - stage.stoneR - 32) : (anchorY + stage.stoneR + 10)
            color: "#e6991b1b"
            border.width: 1
            border.color: "#80fca5a5"
            RowLayout {
                id: forbRow
                anchors.centerIn: parent
                spacing: 5
                RenjuIcon { name: "shield"; size: 12; tone: "#fecaca" }
                OpalText {
                    text: (stage.hoverForbiddenDetail.coord || "") + " · " + (stage.hoverForbiddenDetail.name || "")
                    size: 11.5
                    color: "#fee2e2"
                    font.weight: Font.DemiBold
                }
            }
        }

        // AI Thinking Floating Pill (fallback ONLY on narrow windows where top Dynamic Island hides!)
        Item {
            id: thinkPill
            visible: !!(stage.state && stage.state.aiThinking) && desk.width < 900
            anchors { top: parent.top; right: parent.right; margins: 12 }
            width: thinkRow.implicitWidth + 24
            height: 30
            z: 6
            Rectangle {
                anchors.fill: parent
                radius: 15
                color: ink.dark ? "#d818181b" : "#ebffffff"
                border.width: 1
                border.color: Qt.alpha(ink.accent, 0.55)
            }
            RowLayout {
                id: thinkRow
                anchors.centerIn: parent
                spacing: 7
                Rectangle {
                    width: 8; height: 8; radius: 4; color: ink.accent
                    SequentialAnimation on opacity {
                        running: thinkPill.visible && !ink.reduced
                        loops: Animation.Infinite
                        NumberAnimation { from: 1.0; to: 0.25; duration: 550 }
                        NumberAnimation { from: 0.25; to: 1.0; duration: 550 }
                    }
                }
                OpalText {
                    text: app.aiLiveText || ((app.gpuState.engineLabel || "AlphaRenju 7.0 Apex") + " 深度推演中...")
                    size: 11.5; mono: true; font.weight: Font.DemiBold; color: ink.title
                }
            }
        }

        // Branch Sandbox Floating Pill
        Rectangle {
            visible: !!(stage.state && stage.state.branchActive)
            anchors { top: parent.top; left: parent.left; margins: 12 }
            width: brRow.implicitWidth + 20
            height: 30
            radius: 15
            z: 6
            color: ink.dark ? "#e0112a29" : "#ebf0fdfa"
            border.width: 1
            border.color: "#32c5b8"
            RowLayout {
                id: brRow
                anchors.centerIn: parent
                spacing: 6
                RenjuIcon { name: "branch"; size: 13; tone: "#14b8a6" }
                OpalText { text: "变化分支试下中"; size: 11.5; font.weight: Font.DemiBold; color: ink.dark ? "#5eead4" : "#0f766e" }
                OpalButton {
                    text: "回主谱"
                    size: 11
                    implicitHeight: 22
                    curve: 11
                    onClicked: app.exitBranchMode()
                }
            }
        }

        // Lazy-loaded Native macOS Right-Click Context Menu for Board (0ms startup cost!)
        property var _pendingCtxArgs: null
        Loader {
            id: boardCtxLoader
            active: false
            onLoaded: {
                if (stage._pendingCtxArgs) {
                    const a = stage._pendingCtxArgs
                    stage._pendingCtxArgs = null
                    item.popupAt(a.src, a.x, a.y, a.items)
                }
            }
            sourceComponent: Component {
                OpalContextMenu {
                    onTriggered: function(aid) {
                        if (aid === "hint") app.requestHint()
                        else if (aid === "undo") app.undoMove()
                        else if (aid === "save") app.saveCurrentGameToLibrary()
                        else if (aid === "analyze") app.analyzeCurrentGame()
                        else if (aid === "new") app.startNewGame("")
                        else if (aid === "focus") app.toggleFocusMode()
                    }
                }
            }
        }

        // Pointer Hit-Testing (Seamless zero-deadzone magnetic snapping!)
        MouseArea {
            anchors.fill: parent
            hoverEnabled: true
            acceptedButtons: Qt.LeftButton | Qt.RightButton
            cursorShape: (stage.hoverR >= 0 && stage.hoverC >= 0) ? Qt.PointingHandCursor : Qt.ArrowCursor

            function cellAt(mx, my) {
                const margin = stage.cell * 0.52
                const minB = stage.pad - margin
                const maxB = stage.pad + 14 * stage.cell + margin
                if (mx < minB || mx > maxB || my < minB || my > maxB) return [-1, -1]
                const c = Math.max(0, Math.min(14, Math.round((mx - stage.pad) / stage.cell)))
                const r = Math.max(0, Math.min(14, Math.round((my - stage.pad) / stage.cell)))
                return [r, c]
            }

            onPositionChanged: function(mouse) {
                const pt = cellAt(mouse.x, mouse.y)
                stage.setHoverCell(pt[0], pt[1])
            }
            onExited: stage.setHoverCell(-1, -1)
            onClicked: function(mouse) {
                stage.forceActiveFocus()
                if (mouse.button === Qt.RightButton) {
                    const entries = [
                        { id: "hint", label: "召唤 AI 支招", glyph: "sparkles", shortcut: "H" },
                        { id: "undo", label: "悔棋一步", glyph: "undo", shortcut: "Ctrl+Z" },
                        { separator: true },
                        { id: "save", label: "手动保存当前对局", glyph: "save" },
                        { id: "analyze", label: "全盘复盘雷达分析", glyph: "radar" },
                        { separator: true },
                        { id: "focus", label: app.options.focusMode ? "退出禅意专注" : "进入禅意专注", glyph: "focus", shortcut: "F" },
                        { id: "new", label: "重新开始新局", glyph: "refresh", shortcut: "Ctrl+N" }
                    ]
                    if (boardCtxLoader.item) {
                        boardCtxLoader.item.popupAt(boardFrame, mouse.x, mouse.y, entries)
                    } else {
                        stage._pendingCtxArgs = { src: boardFrame, x: mouse.x, y: mouse.y, items: entries }
                        boardCtxLoader.active = true
                    }
                    return
                }
                const pt = cellAt(mouse.x, mouse.y)
                if (pt[0] >= 0 && pt[1] >= 0) {
                    stage.kbR = pt[0]
                    stage.kbC = pt[1]
                    app.clickBoard(pt[0], pt[1])
                }
            }
        }
    }

    Keys.onPressed: function(event) {
        if (event.key === Qt.Key_Up) { kbR = Math.max(0, kbR - 1); setHoverCell(-1, -1); event.accepted = true }
        else if (event.key === Qt.Key_Down) { kbR = Math.min(14, kbR + 1); setHoverCell(-1, -1); event.accepted = true }
        else if (event.key === Qt.Key_Left) { kbC = Math.max(0, kbC - 1); setHoverCell(-1, -1); event.accepted = true }
        else if (event.key === Qt.Key_Right) { kbC = Math.min(14, kbC + 1); setHoverCell(-1, -1); event.accepted = true }
        else if (event.key === Qt.Key_Return || event.key === Qt.Key_Enter || event.key === Qt.Key_Space) {
            app.clickBoard(kbR, kbC)
            event.accepted = true
        }
    }
}
