#version 460 core
#include <flutter/runtime_effect.glsl>

// Flutter ImageFilter.shader binds uSize (vec2) as floats 0..1 and uTexture as sampler 0.
// Refined Apple HIG Liquid Glass filter: monotonic edge Snell refraction + 1.24x saturation vibrancy lift.
uniform vec2 uSize;
uniform float uRadius;      // Corner radius in px
uniform float uDarkMode;    // 0.0 light, 1.0 dark
uniform float uRefraction;  // Edge optical Snell refraction strength (restrained: 6.0..10.0)
uniform float uDispersion;  // Subtle RGB chromatic prism shift (restrained: 0.6..1.1)
uniform float uMagnify;     // Optical center dome magnification (0.0 flat, 0.045 droplet)
uniform sampler2D uTexture;

out vec4 fragColor;

float sdRoundBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

vec3 boostSaturation(vec3 rgb, float sat) {
    float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    return mix(vec3(luma), rgb, sat);
}

void main() {
    vec2 frag = FlutterFragCoord().xy;
    vec2 size = max(uSize, vec2(1.0));
    vec2 halfSize = size * 0.5;
    vec2 p = frag - halfSize;

    float r = min(uRadius, min(halfSize.x, halfSize.y));
    float d = sdRoundBox(p, halfSize, r);

    // Proportional curved glass bevel band
    float bevelW = clamp(min(size.x, size.y) * 0.24, 6.0, 15.0);
    float edgeDist = max(-d, 0.0);
    float tEdge = clamp(1.0 - edgeDist / bevelW, 0.0, 1.0);
    float bevelBand = tEdge * tEdge * (3.0 - 2.0 * tEdge);

    // Analytic outward normal of the rounded glass bevel
    vec2 eps = vec2(0.85, 0.0);
    vec2 grad = vec2(
        sdRoundBox(p + eps.xy, halfSize, r) - sdRoundBox(p - eps.xy, halfSize, r),
        sdRoundBox(p + eps.yx, halfSize, r) - sdRoundBox(p - eps.yx, halfSize, r)
    );
    vec2 nrm = length(grad) > 0.0001 ? normalize(grad) : vec2(0.0);

    // Monotonic non-folding Fresnel edge bending (clamped below 0.72 * bevelW)
    float safeRefract = min(uRefraction, bevelW * 0.70);
    vec2 magShift = -p * uMagnify * (1.0 - bevelBand * 0.60);
    vec2 refractPx = magShift - nrm * (pow(bevelBand, 1.80) * safeRefract);
    vec2 chromaPx = nrm * (pow(bevelBand, 2.20) * min(uDispersion, 1.25));

    vec2 uvR = clamp((frag + refractPx + chromaPx) / size, vec2(0.002), vec2(0.998));
    vec2 uvG = clamp((frag + refractPx) / size, vec2(0.002), vec2(0.998));
    vec2 uvB = clamp((frag + refractPx - chromaPx) / size, vec2(0.002), vec2(0.998));

    float red = texture(uTexture, uvR).r;
    float grn = texture(uTexture, uvG).g;
    float blu = texture(uTexture, uvB).b;
    float alp = texture(uTexture, uvG).a;
    vec3 col = boostSaturation(vec3(red, grn, blu), 1.24);

    // Delicate 45-degree specular sheen hairline
    float rim = 1.0 - smoothstep(0.0, 1.4, edgeDist);
    float diag = dot(nrm, normalize(vec2(-0.72, -0.69)));
    float glintPrimary = pow(max(diag, 0.0), 3.2);
    float glintSecondary = pow(max(-diag, 0.0), 3.6) * 0.45;
    float specular = rim * (glintPrimary * 0.48 + glintSecondary + 0.04);

    vec3 glassLift = mix(vec3(1.0, 1.0, 1.0), vec3(0.90, 0.95, 1.0), uDarkMode);
    float tintAlpha = mix(0.09, 0.04, uDarkMode);
    col = mix(col, glassLift, tintAlpha * (0.25 + 0.75 * bevelBand));
    col += glassLift * specular * mix(0.30, 0.24, uDarkMode);

    fragColor = vec4(clamp(col, 0.0, 1.0), max(alp, 0.98));
}
