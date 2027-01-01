#version 440

// Apple HIG Immediate-Layer-Only Weightless Liquid Glass Optical Shader (Qt 6.9 Direct3D11 / OpenGL / Metal)
// 1:1 port of the perfected mobile `droplet_lens.frag`:
// - Wide circular-dome glass bevel (~30% of droplet height) with strictly non-folding Snell refraction
// - Silky 5-tap micro-softening & pearlescent RGB spectral dispersion strictly on the curved rim
// - Immediate-layer-only refraction (pill shell, curved pill rim, active labels/track) — zero noisy page flicker
// - Weightless transparent crystal overhang outside the pill border + crisp 45° diagonal catchlight rim
layout(location = 0) in vec2 qt_TexCoord0;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform buf {
    mat4 qt_Matrix;
    float qt_Opacity;
    vec2 dropletSize;    // (w, h) of droplet in logical px (already jelly-sized geometrically!)
    vec2 dropletInPill;  // (x, y) top-left of droplet inside immediate pill/track
    vec2 pillSize;       // (w, h) of immediate pill/track in logical px
    vec4 pillBg;         // rgb = immediate track fill tint (adapts to Opal/StarSea/Sakura/Monochrome!)
    float darkMode;      // 1.0 dark, 0.0 light
    float intensity;     // 0.0..1.0 bloom intensity
    float pillOpacity;   // 0.96 for segmented tabs (masks base labels cleanly), 0.0 for clear slider/switch glass
} u;

layout(binding = 1) uniform sampler2D activeLabels;

float sdRoundBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

float pillMaskAt(vec2 pillPx) {
    vec2 pHalf = max(u.pillSize, vec2(2.0)) * 0.5;
    float pRad = min(pHalf.x, pHalf.y);
    float pd = sdRoundBox(pillPx - pHalf, pHalf, pRad);
    return 1.0 - smoothstep(-1.0, 1.0, pd);
}

float pillRimAt(vec2 pillPx) {
    vec2 pHalf = max(u.pillSize, vec2(2.0)) * 0.5;
    float pRad = min(pHalf.x, pHalf.y);
    float pd = abs(sdRoundBox(pillPx - pHalf, pHalf, pRad));
    return 1.0 - smoothstep(0.0, 1.45, pd);
}

vec4 sampleActiveRaw(vec2 px) {
    if (u.pillSize.x < 1.0 || u.pillSize.y < 1.0) return vec4(0.0);
    if (px.x < 0.0 || px.y < 0.0 || px.x > u.pillSize.x || px.y > u.pillSize.y) return vec4(0.0);
    vec2 uv = clamp(px / u.pillSize, vec2(0.001), vec2(0.999));
    return texture(activeLabels, uv);
}

vec4 sampleActiveSmooth(vec2 px, float blurPx) {
    vec4 c = sampleActiveRaw(px);
    if (blurPx < 0.18) {
        return c;
    }
    vec4 n1 = sampleActiveRaw(px + vec2( blurPx, 0.0));
    vec4 n2 = sampleActiveRaw(px + vec2(-blurPx, 0.0));
    vec4 n3 = sampleActiveRaw(px + vec2(0.0,  blurPx));
    vec4 n4 = sampleActiveRaw(px + vec2(0.0, -blurPx));
    return c * 0.44 + (n1 + n2 + n3 + n4) * 0.14;
}

void main() {
    vec2 size = max(u.dropletSize, vec2(2.0));
    vec2 frag = qt_TexCoord0 * size;
    vec2 halfSize = size * 0.5;
    vec2 p = frag - halfSize;

    float r = min(halfSize.x, halfSize.y);
    float d = sdRoundBox(p, halfSize, r);

    // Smooth anti-aliased stadium clip
    float mask = 1.0 - smoothstep(-0.75, 0.75, d);

    // Wide circular-dome glass bevel (~30% of droplet height, exact 1:1 mobile ratio)
    float minDim = min(size.x, size.y);
    float bevelW = clamp(minDim * 0.30, 10.5, 22.0);
    float edgeDist = max(-d, 0.0);
    float tEdge = clamp(1.0 - edgeDist / bevelW, 0.0, 1.0);

    // True circular glass-dome curvature profile `1 - sqrt(1 - (0.94*t)^2)`
    float tClamped = tEdge * 0.94;
    float domeCurve = (1.0 - sqrt(max(0.0, 1.0 - tClamped * tClamped))) / (1.0 - sqrt(1.0 - 0.94 * 0.94));
    float outerLip = 1.0 - smoothstep(0.0, max(4.0, bevelW * 0.36), edgeDist);

    // Analytic outward normal of the rounded capsule contour
    vec2 eps = vec2(0.85, 0.0);
    vec2 grad = vec2(
        sdRoundBox(p + eps.xy, halfSize, r) - sdRoundBox(p - eps.xy, halfSize, r),
        sdRoundBox(p + eps.yx, halfSize, r) - sdRoundBox(p - eps.yx, halfSize, r)
    );
    vec2 nrm = length(grad) > 0.0001 ? normalize(grad) : vec2(0.0);

    // 1. Juicy convex center lift + wide circular-dome Snell refraction (immediate layer only!)
    bool isTallBar = size.y > 58.0;
    vec2 magShift = -p * (0.058 * u.intensity) * (1.0 - domeCurve * 0.45);
    float maxBendX = bevelW * 0.68;
    float maxBendY = bevelW * (isTallBar ? 0.56 : 0.48);
    vec2 bendShift = -vec2(nrm.x * maxBendX, nrm.y * maxBendY) * (domeCurve * u.intensity);
    vec2 refractPx = magShift + bendShift;

    // 2. Silky pearlescent RGB spectral dispersion strictly on the outer curved glass rim
    float chMax = clamp(bevelW * 0.115, 0.95, 2.35);
    vec2 chromaPx = nrm * (pow(domeCurve, 1.35) * chMax * u.intensity);
    float bevelBlur = pow(domeCurve, 1.15) * 1.60 * u.intensity;

    // Refract ONLY the immediate underlying pill/track surface & its curved border hairline
    vec2 pillBase = u.dropletInPill + frag + refractPx * 0.94;
    float pmR = pillMaskAt(pillBase + chromaPx * 0.90);
    float pmG = pillMaskAt(pillBase);
    float pmB = pillMaskAt(pillBase - chromaPx * 0.90);

    vec3 defaultInside = mix(vec3(0.955, 0.965, 0.985), vec3(0.115, 0.120, 0.138), u.darkMode);
    vec3 pillInsideCol = mix(defaultInside, u.pillBg.rgb, clamp(u.pillBg.a, 0.0, 0.85));
    vec3 overhangTint = mix(vec3(0.98, 0.99, 1.0), vec3(0.18, 0.21, 0.26), u.darkMode);
    vec3 baseCol = mix(overhangTint, pillInsideCol, pmG * step(0.05, u.pillOpacity));

    // Subtle spectral prism along the refracted pill boundary edge (warm amber / cool cyan split)
    float pillEdgeGain = step(0.05, u.pillOpacity);
    vec3 pillEdgePrism = vec3(
        max(pmR - pmG, 0.0) * 0.42,
        0.0,
        max(pmB - pmG, 0.0) * 0.48
    ) * pillEdgeGain;
    baseCol += pillEdgePrism * mix(0.32, 0.26, u.darkMode);

    // Refracted curved hairline of the immediate pill border sweeping inside the glass bevel
    float prR = pillRimAt(pillBase + chromaPx * 0.90) * pillEdgeGain;
    float prG = pillRimAt(pillBase) * pillEdgeGain;
    float prB = pillRimAt(pillBase - chromaPx * 0.90) * pillEdgeGain;
    vec3 pillRimCol = mix(vec3(0.58, 0.64, 0.72), vec3(0.88, 0.93, 1.0), u.darkMode);
    baseCol = mix(baseCol, pillRimCol, clamp(prG * mix(0.28, 0.22, u.darkMode), 0.0, 1.0));
    baseCol += vec3(max(prR - prG, 0.0) * 0.34, 0.0, max(prB - prG, 0.0) * 0.38) *
               mix(0.42, 0.34, u.darkMode);

    // Sample immediate-layer active labels / track texture with sweeping curved refraction
    vec2 iconRefract = magShift * 0.86 + vec2(bendShift.x * 0.80, bendShift.y * 0.54);
    vec2 iconBase = u.dropletInPill + frag + iconRefract;
    float iconBlur = bevelBlur * 0.55;
    vec4 iR = sampleActiveSmooth(iconBase + chromaPx * 0.92, iconBlur);
    vec4 iG = sampleActiveSmooth(iconBase, iconBlur * 0.40);
    vec4 iB = sampleActiveSmooth(iconBase - chromaPx * 0.92, iconBlur);

    // Qt ShaderEffectSource produces premultiplied RGBA -> unpremultiply cleanly before mixing
    vec3 coreIcon = iG.a > 0.002 ? clamp(iG.rgb / iG.a, 0.0, 1.0) : vec3(0.04, 0.52, 1.0);
    vec3 col = mix(baseCol, coreIcon, iG.a);

    // Pearlescent warm-amber & cyan-blue spectral fringes strictly on curved rim labels/track
    float edgeMask = pow(domeCurve, 1.25) * (0.45 + 0.55 * outerLip);
    float redFringe = max(iR.a - iG.a, 0.0) * edgeMask;
    float cyanFringe = max(iB.a - iG.a, 0.0) * edgeMask;
    col += vec3(1.0, 0.46, 0.22) * redFringe * 0.48;
    col += vec3(0.24, 0.86, 1.0) * cyanFringe * 0.54;

    // 3. Pure Weightless Crystal Light Reflections + Crisp Light-Mode Refractive Contour Hairline
    float topSheen = smoothstep(0.40, 0.0, frag.y / size.y) * (1.0 - domeCurve * 0.35);
    col += vec3(1.0) * topSheen * mix(0.16, 0.065, u.darkMode);

    float bottomCaustic = smoothstep(0.58, 1.0, frag.y / size.y) * pow(domeCurve, 1.15);
    col += mix(vec3(0.70, 0.89, 1.0), vec3(0.46, 0.84, 1.0), u.darkMode) *
           bottomCaustic * mix(0.20, 0.16, u.darkMode);

    // Crisp razor-fine 1.2px optical rim (subtle cool-silver in Light Mode + 45° diagonal catchlights)
    float rim = 1.0 - smoothstep(0.0, 1.25, edgeDist);
    float lightContour = rim * (1.0 - u.darkMode) * 0.32;
    col = mix(col, vec3(0.48, 0.54, 0.64), lightContour);

    float diag = dot(nrm, normalize(vec2(-0.70, -0.71)));
    float glintTL = pow(max(diag, 0.0), 3.2);
    float glintBR = pow(max(-diag, 0.0), 3.6) * 0.56;
    float rimSpec = rim * (glintTL * 0.70 + glintBR + 0.07);
    col += mix(vec3(1.0), vec3(0.90, 0.96, 1.0), u.darkMode) * rimSpec * mix(0.62, 0.46, u.darkMode);

    // Weightless premultiplied alpha output
    float overhangAlpha = clamp(
        rim * 0.84 + bottomCaustic * 0.56 + topSheen * 0.36 + prG * 0.55 + 0.16,
        0.0,
        1.0
    );
    float baseAlpha = clamp(max(pmG * u.pillOpacity, max(iG.a, overhangAlpha)), 0.0, 1.0);
    float outA = clamp(mask * u.intensity * baseAlpha * u.qt_Opacity, 0.0, 1.0);
    fragColor = vec4(clamp(col, 0.0, 1.0) * outA, outA);
}
