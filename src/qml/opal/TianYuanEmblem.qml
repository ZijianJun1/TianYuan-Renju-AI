import QtQuick

// Bespoke Obsidian & Champagne-Gold Renju App Emblem (1:1 Port of Mobile `TianYuanEmblem`):
// Deep satin obsidian squircle + etched champagne-gold 3x3 Renju star-point grid
// + luminous central 天元 point + sculpted 3D glossy black obsidian & pearl ivory stones.
Item {
    id: emblem
    property real size: 38
    property real cornerRadius: size * 0.25
    width: size
    height: size
    implicitWidth: size
    implicitHeight: size

    Canvas {
        id: cv
        anchors.fill: parent
        renderTarget: Canvas.FramebufferObject
        antialiasing: true
        onWidthChanged: if (visible) requestPaint()
        onHeightChanged: if (visible) requestPaint()
        onVisibleChanged: if (visible) requestPaint()
        onAvailableChanged: if (available && visible) requestPaint()
        Component.onCompleted: requestPaint()

        function roundedRectPath(ctx, x, y, w, h, r) {
            ctx.beginPath()
            ctx.moveTo(x + r, y)
            ctx.arcTo(x + w, y, x + w, y + h, r)
            ctx.arcTo(x + w, y + h, x, y + h, r)
            ctx.arcTo(x, y + h, x, y, r)
            ctx.arcTo(x, y, x + w, y, r)
            ctx.closePath()
        }

        onPaint: {
            var ctx = getContext("2d")
            var w = width, h = height
            if (w <= 2 || h <= 2) return
            ctx.clearRect(0, 0, w, h)
            var rad = emblem.cornerRadius

            ctx.save()
            roundedRectPath(ctx, 0.5, 0.5, w - 1, h - 1, rad)
            ctx.clip()

            // 1. Deep obsidian satin lacquer background
            var bg = ctx.createLinearGradient(0, 0, w, h)
            bg.addColorStop(0.0, "#282b36")
            bg.addColorStop(0.55, "#13151c")
            bg.addColorStop(1.0, "#0a0b0f")
            ctx.fillStyle = bg
            ctx.fillRect(0, 0, w, h)

            // 2. Warm champagne-gold ambient radial glow at center
            var cx = w * 0.5, cy = h * 0.5
            var glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, w * 0.52)
            glow.addColorStop(0.0, "rgba(244, 198, 104, 0.24)")
            glow.addColorStop(0.48, "rgba(212, 155, 56, 0.08)")
            glow.addColorStop(1.0, "rgba(0, 0, 0, 0.0)")
            ctx.fillStyle = glow
            ctx.fillRect(0, 0, w, h)

            // 3. Delicate etched champagne-gold 3x3 Renju star-point grid
            var gGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, w * 0.46)
            gGrad.addColorStop(0.0, "rgba(235, 195, 116, 0.62)")
            gGrad.addColorStop(0.65, "rgba(212, 159, 69, 0.18)")
            gGrad.addColorStop(1.0, "rgba(212, 159, 69, 0.0)")
            ctx.strokeStyle = gGrad
            ctx.lineWidth = Math.max(0.7, w * 0.024)
            ctx.lineCap = "round"
            var margin = w * 0.16
            var step = (w - margin * 2.0) / 2.0
            for (var i = 0; i < 3; i++) {
                var p = margin + i * step
                ctx.beginPath()
                ctx.moveTo(p, margin * 0.65)
                ctx.lineTo(p, h - margin * 0.65)
                ctx.stroke()
                ctx.beginPath()
                ctx.moveTo(margin * 0.65, p)
                ctx.lineTo(w - margin * 0.65, p)
                ctx.stroke()
            }

            // 4. Luminous golden 天元 (Tengen) star point at exact center
            ctx.fillStyle = "rgba(246, 199, 107, 0.28)"
            ctx.beginPath(); ctx.arc(cx, cy, w * 0.072, 0, Math.PI * 2); ctx.fill()
            ctx.fillStyle = "#f6cb72"
            ctx.beginPath(); ctx.arc(cx, cy, w * 0.042, 0, Math.PI * 2); ctx.fill()

            var stoneR = w * 0.188

            // 5. Sculpted 3D Pearl Ivory White Stone (top-right quadrant)
            var wx = w * 0.65, wy = h * 0.35
            ctx.fillStyle = "rgba(0, 0, 0, 0.42)"
            ctx.beginPath(); ctx.arc(wx + w * 0.015, wy + h * 0.032, stoneR * 1.04, 0, Math.PI * 2); ctx.fill()

            var wGrad = ctx.createRadialGradient(wx - stoneR * 0.35, wy - stoneR * 0.38, stoneR * 0.05, wx, wy, stoneR * 1.05)
            wGrad.addColorStop(0.0, "#ffffff")
            wGrad.addColorStop(0.58, "#e7eaf2")
            wGrad.addColorStop(1.0, "#b5bccb")
            ctx.fillStyle = wGrad
            ctx.beginPath(); ctx.arc(wx, wy, stoneR, 0, Math.PI * 2); ctx.fill()

            // 6. Sculpted 3D Glossy Obsidian Black Stone (bottom-left quadrant) with warm gold rim kiss
            var bx = w * 0.35, by = h * 0.65
            ctx.fillStyle = "rgba(0, 0, 0, 0.55)"
            ctx.beginPath(); ctx.arc(bx + w * 0.015, by + h * 0.035, stoneR * 1.06, 0, Math.PI * 2); ctx.fill()

            var bGrad = ctx.createRadialGradient(bx - stoneR * 0.34, by - stoneR * 0.38, stoneR * 0.05, bx, by, stoneR * 1.05)
            bGrad.addColorStop(0.0, "#5d6373")
            bGrad.addColorStop(0.54, "#1a1d25")
            bGrad.addColorStop(1.0, "#050608")
            ctx.fillStyle = bGrad
            ctx.beginPath(); ctx.arc(bx, by, stoneR, 0, Math.PI * 2); ctx.fill()

            // Specular crescent on black stone
            var spx = bx - stoneR * 0.30, spy = by - stoneR * 0.32
            var bSpec = ctx.createRadialGradient(spx, spy, 0, spx, spy, stoneR * 0.25)
            bSpec.addColorStop(0.0, "rgba(255, 255, 255, 0.60)")
            bSpec.addColorStop(1.0, "rgba(255, 255, 255, 0.0)")
            ctx.fillStyle = bSpec
            ctx.beginPath(); ctx.arc(spx, spy, stoneR * 0.25, 0, Math.PI * 2); ctx.fill()

            // Warm champagne gold rim highlight on black stone
            var bRim = ctx.createLinearGradient(bx - stoneR, by - stoneR, bx + stoneR, by + stoneR)
            bRim.addColorStop(0.0, "rgba(246, 204, 120, 0.42)")
            bRim.addColorStop(0.5, "rgba(255, 255, 255, 0.0)")
            bRim.addColorStop(1.0, "rgba(240, 190, 98, 0.24)")
            ctx.strokeStyle = bRim
            ctx.lineWidth = Math.max(0.6, w * 0.022)
            ctx.beginPath(); ctx.arc(bx, by, stoneR - Math.max(0.5, w * 0.014), 0, Math.PI * 2); ctx.stroke()

            // 7. Studio top-edge glass sheen
            var gloss = ctx.createLinearGradient(0, 0, 0, h * 0.42)
            gloss.addColorStop(0.0, "rgba(255, 255, 255, 0.14)")
            gloss.addColorStop(1.0, "rgba(255, 255, 255, 0.0)")
            ctx.fillStyle = gloss
            ctx.fillRect(0, 0, w, h * 0.42)

            ctx.restore()

            // 8. Hairline champagne-gold outer squircle rim
            var rimGrad = ctx.createLinearGradient(0, 0, w, h)
            rimGrad.addColorStop(0.0, "rgba(245, 210, 139, 0.42)")
            rimGrad.addColorStop(0.5, "rgba(255, 255, 255, 0.10)")
            rimGrad.addColorStop(1.0, "rgba(224, 177, 88, 0.25)")
            var inset = Math.max(0.6, w * 0.018)
            ctx.strokeStyle = rimGrad
            ctx.lineWidth = Math.max(0.75, w * 0.024)
            roundedRectPath(ctx, inset, inset, w - inset * 2, h - inset * 2, Math.max(2, rad - inset))
            ctx.stroke()
        }
    }
}
