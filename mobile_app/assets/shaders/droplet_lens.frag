#version 460 core
#include <flutter/runtime_effect.glsl>

// Apple HIG Immediate-Layer-Only Weightless Liquid Glass Optical Shader (Web CanvasKit + Android Impeller)
// Refracts ONLY the immediate pill/track layer directly beneath the droplet (pill shell, curved pill rim,
// and active icons/labels) — zero distracting underlying page/board content flickering through during rapid swipes!
// - Wide circular-dome glass bevel (~30% of droplet height) with strictly non-folding Snell refraction
// - Silky 5-tap micro-softening & pearlescent RGB spectral dispersion strictly on the curved rim
// - Clean mask over the immediate pill interior (zero double-vision ghosting of base icons/labels)
// - Weightless transparent crystal overhang outside the pill border + crisp Light Mode 1px contour hairline
uniform vec2 uDropletSize;      // (w, h) of droplet in logical px (already jelly-sized geometrically!)
uniform vec2 uDropletInPill;    // (x, y) top-left of droplet inside immediate pill/track RepaintBoundary
uniform vec2 uPillSize;         // (w, h) of immediate pill/track RepaintBoundary in logical px
uniform float uDarkMode;        // 1.0 dark, 0.0 light
uniform float uIntensity;       // 0.0..1.0 bloom intensity
uniform sampler2D uBlueIcons;   // Snapshot of active tab icons / active segment labels

out vec4 fragColor;

float sdRoundBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

float pillMaskAt(vec2 pillPx) {
    vec2 pHalf = max(uPillSize, vec2(2.0)) * 0.5;
    float pRad = min(pHalf.x, pHalf.y);
    float pd = sdRoundBox(pillPx - pHalf, pHalf, pRad);
    return 1.0 - smoothstep(-1.0, 1.0, pd);
}

float pillRimAt(vec2 pillPx) {
    vec2 pHalf = max(uPillSize, vec2(2.0)) * 0.5;
    float pRad = min(pHalf.x, pHalf.y);
    float pd = abs(sdRoundBox(pillPx - pHalf, pHalf, pRad));
    return 1.0 - smoothstep(0.0, 1.45, pd);
}

vec4 sampleBlueIconRaw(vec2 px) {
    if (uPillSize.x < 1.0 || uPillSize.y < 1.0) return vec4(0.0);
    if (px.x < 0.0 || px.y < 0.0 || px.x > uPillSize.x || px.y > uPillSize.y) return vec4(0.0);
    vec2 uv = clamp(px / uPillSize, vec2(0.001), vec2(0.999));
    return texture(uBlueIcons, uv);
}

vec4 sampleBlueIconSmooth(vec2 px, float blurPx) {
    vec4 c = sampleBlueIconRaw(px);
    if (blurPx < 0.18) {
        return c;
    }
    vec4 n1 = sampleBlueIconRaw(px + vec2( blurPx, 0.0));
    vec4 n2 = sampleBlueIconRaw(px + vec2(-blurPx, 0.0));
    vec4 n3 = sampleBlueIconRaw(px + vec2(0.0,  blurPx));
    vec4 n4 = sampleBlueIconRaw(px + vec2(0.0, -blurPx));
    return c * 0.44 + (n1 + n2 + n3 + n4) * 0.14;
}

void main() {
    vec2 frag = FlutterFragCoord().xy;
    vec2 size = max(uDropletSize, vec2(1.0));
    vec2 halfSize = size * 0.5;
    vec2 p = frag - halfSize;

    float r = min(halfSize.x, halfSize.y);
    float d = sdRoundBox(p, halfSize, r);

    // Smooth anti-aliased stadium clip (single exit path — zero early returns)
    float mask = 1.0 - smoothstep(-0.75, 0.75, d);

    // Wide circular-dome glass bevel (~30% of droplet height):
    // - 76px Tab Bar droplet -> bevelW = 22px (generous sweeping optical rim!)
    // - 50px Segmented Slider -> bevelW = 15px (rich edge bending while keeping center text sharp!)
    float minDim = min(size.x, size.y);
    float bevelW = clamp(minDim * 0.30, 10.5, 22.0);
    float edgeDist = max(-d, 0.0);
    float tEdge = clamp(1.0 - edgeDist / bevelW, 0.0, 1.0);

    // True circular glass-dome curvature profile `1 - sqrt(1 - (0.94*t)^2)`:
    // zero slope entering center, progressive spherical curvature toward lip, ZERO vertical comet streaking!
    float tClamped = tEdge * 0.94;
    float domeCurve = (1.0 - sqrt(max(0.0, 1.0 - tClamped * tClamped))) / (1.0 - sqrt(1.0 - 0.94 * 0.94));
    float outerLip = 1.0 - smoothstep(0.0, max(4.5, bevelW * 0.36), edgeDist);

    // Analytic outward normal of the rounded capsule contour
    vec2 eps = vec2(0.85, 0.0);
    vec2 grad = vec2(
        sdRoundBox(p + eps.xy, halfSize, r) - sdRoundBox(p - eps.xy, halfSize, r),
        sdRoundBox(p + eps.yx, halfSize, r) - sdRoundBox(p - eps.yx, halfSize, r)
    );
    vec2 nrm = length(grad) > 0.0001 ? normalize(grad) : vec2(0.0);

    // 1. Juicy convex center lift + wide circular-dome Snell refraction (pure immediate layer!)
    bool isTallBar = size.y > 58.0;
    vec2 magShift = -p * (0.058 * uIntensity) * (1.0 - domeCurve * 0.45);
    float maxBendX = bevelW * 0.68;
    float maxBendY = bevelW * (isTallBar ? 0.56 : 0.48);
    vec2 bendShift = -vec2(nrm.x * maxBendX, nrm.y * maxBendY) * (domeCurve * uIntensity);
    vec2 refractPx = magShift + bendShift;

    // 2. Silky pearlescent RGB spectral dispersion strictly on the outer curved glass rim
    float chMax = clamp(bevelW * 0.115, 0.95, 2.35);
    vec2 chromaPx = nrm * (pow(domeCurve, 1.35) * chMax * uIntensity);
    float bevelBlur = pow(domeCurve, 1.15) * 1.60 * uIntensity;

    // Refract ONLY the immediate underlying pill/track surface & its curved border hairline!
    vec2 pillBase = uDropletInPill + frag + refractPx * 0.94;
    float pmR = pillMaskAt(pillBase + chromaPx * 0.90);
    float pmG = pillMaskAt(pillBase);
    float pmB = pillMaskAt(pillBase - chromaPx * 0.90);

    // Calm, luminous frosted-crystal surface for the immediate pill beneath (zero noisy page bleed!)
    vec3 pillInsideCol = mix(vec3(0.955, 0.965, 0.985), vec3(0.105, 0.112, 0.128), uDarkMode);
    vec3 overhangTint = mix(vec3(0.98, 0.99, 1.0), vec3(0.18, 0.21, 0.26), uDarkMode);
    vec3 baseCol = mix(overhangTint, pillInsideCol, pmG);

    // Subtle spectral prism along the refracted pill boundary edge (warm amber / cool cyan split)
    vec3 pillEdgePrism = vec3(
        max(pmR - pmG, 0.0) * 0.42,
        0.0,
        max(pmB - pmG, 0.0) * 0.48
    );
    baseCol += pillEdgePrism * mix(0.32, 0.26, uDarkMode);

    // Refracted curved hairline of the immediate pill border sweeping inside the glass bevel
    float prR = pillRimAt(pillBase + chromaPx * 0.90);
    float prG = pillRimAt(pillBase);
    float prB = pillRimAt(pillBase - chromaPx * 0.90);
    vec3 pillRimCol = mix(vec3(0.58, 0.64, 0.72), vec3(0.88, 0.93, 1.0), uDarkMode);
    baseCol = mix(baseCol, pillRimCol, clamp(prG * mix(0.28, 0.22, uDarkMode), 0.0, 1.0));
    baseCol += vec3(max(prR - prG, 0.0) * 0.34, 0.0, max(prB - prG, 0.0) * 0.38) *
               mix(0.42, 0.34, uDarkMode);

    // Sample immediate-layer active icons/labels with sweeping curved refraction along left/right rim
    vec2 iconRefract = magShift * 0.86 + vec2(bendShift.x * 0.80, bendShift.y * 0.54);
    vec2 iconBase = uDropletInPill + frag + iconRefract;
    float iconBlur = bevelBlur * 0.55;
    vec4 iR = sampleBlueIconSmooth(iconBase + chromaPx * 0.92, iconBlur);
    vec4 iG = sampleBlueIconSmooth(iconBase, iconBlur * 0.40);
    vec4 iB = sampleBlueIconSmooth(iconBase - chromaPx * 0.92, iconBlur);

    vec3 coreIcon = iG.a > 0.002 ? (iG.rgb / iG.a) : vec3(0.04, 0.52, 1.0);
    vec3 col = mix(baseCol, coreIcon, iG.a);

    // Pearlescent warm-amber & cyan-blue spectral fringes strictly on curved rim icons/labels
    float edgeMask = pow(domeCurve, 1.25) * (0.45 + 0.55 * outerLip);
    float redFringe = max(iR.a - iG.a, 0.0) * edgeMask;
    float cyanFringe = max(iB.a - iG.a, 0.0) * edgeMask;
    col += vec3(1.0, 0.46, 0.22) * redFringe * 0.48;
    col += vec3(0.24, 0.86, 1.0) * cyanFringe * 0.54;

    // 3. Pure Weightless Crystal Light Reflections + Crisp Light-Mode Refractive Contour Hairline
    float topSheen = smoothstep(0.40, 0.0, frag.y / size.y) * (1.0 - domeCurve * 0.35);
    col += vec3(1.0) * topSheen * mix(0.14, 0.055, uDarkMode);

    float bottomCaustic = smoothstep(0.58, 1.0, frag.y / size.y) * pow(domeCurve, 1.15);
    col += mix(vec3(0.70, 0.89, 1.0), vec3(0.46, 0.84, 1.0), uDarkMode) *
           bottomCaustic * mix(0.18, 0.14, uDarkMode);

    // Crisp razor-fine 1.2px optical rim (subtle cool-silver in Light Mode + 45° diagonal catchlights)
    float rim = 1.0 - smoothstep(0.0, 1.25, edgeDist);
    float lightContour = rim * (1.0 - uDarkMode) * 0.32;
    col = mix(col, vec3(0.48, 0.54, 0.64), lightContour);

    float diag = dot(nrm, normalize(vec2(-0.70, -0.71)));
    float glintTL = pow(max(diag, 0.0), 3.2);
    float glintBR = pow(max(-diag, 0.0), 3.6) * 0.56;
    float rimSpec = rim * (glintTL * 0.68 + glintBR + 0.06);
    col += mix(vec3(1.0), vec3(0.90, 0.96, 1.0), uDarkMode) * rimSpec * mix(0.60, 0.44, uDarkMode);

    // Premultiplied alpha:
    // - Inside the immediate pill (`pmG = 1`): 0.96 solid crystal mask cleanly replaces un-refracted base icons
    //   (zero double-ghosting of base white/black icons beneath the refracted blue icons!).
    // - Outside the pill overhang (`pmG = 0`): airy weightless crystal overhang (zero underlying page capture/flicker!).
    float overhangAlpha = clamp(
        rim * 0.82 + bottomCaustic * 0.55 + topSheen * 0.35 + prG * 0.55 + 0.15,
        0.0,
        1.0
    );
    float baseAlpha = clamp(max(pmG * 0.96, max(iG.a, overhangAlpha)), 0.0, 1.0);
    float outA = clamp(mask * uIntensity * baseAlpha, 0.0, 1.0);
    fragColor = vec4(clamp(col, 0.0, 1.0) * outA, outA);
}
