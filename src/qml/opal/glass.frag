#version 440

// Opal 2.5 macOS Tahoe Liquid Glass Optics Shader (HoshiToolbox Standard):
// - Exact circular rounded-rect SDF (0.00px match to QML Rectangle radius & capsule pills)
// - 13-tap dual-ring optical frost prefilter
// - Snell rim refraction + subtle Cauchy RGB chromatic dispersion
// - Dual-lobe sky specular rim + pointer-following liquid caustic shimmer
layout(location = 0) in vec2 qt_TexCoord0;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform buf {
    mat4 qt_Matrix;
    float qt_Opacity;
    vec2 dimensions;
    vec2 pointer;
    vec4 frost;      // rgb = material veil tint, a = veil strength
    float curve;     // corner radius in px
    float glint;     // 0..1 pointer hover shimmer
    float bend;      // 0..1 interactive refraction boost
    float darkMode;  // 0.0 light, 1.0 dark
} u;

layout(binding = 1) uniform sampler2D plate;

float roundedRectSdf(vec2 p, vec2 halfSize, float r) {
    vec2 q = abs(p) - (halfSize - vec2(r));
    vec2 o = max(q, vec2(0.0));
    float outer = length(o);
    float inner = min(max(q.x, q.y), 0.0);
    return outer + inner - r;
}

vec3 sampleFrost13(vec2 uv, vec2 stepPx) {
    vec2 s1 = stepPx;
    vec2 s2 = stepPx * 2.15;
    vec3 c = texture(plate, clamp(uv, vec2(0.002), vec2(0.998))).rgb * 0.24;
    c += (texture(plate, clamp(uv + vec2(s1.x, 0.0), vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv - vec2(s1.x, 0.0), vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv + vec2(0.0, s1.y), vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv - vec2(0.0, s1.y), vec2(0.002), vec2(0.998))).rgb) * 0.11;
    vec2 d = s2 * 0.7071;
    c += (texture(plate, clamp(uv + vec2(s2.x, 0.0), vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv - vec2(s2.x, 0.0), vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv + vec2(0.0, s2.y), vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv - vec2(0.0, s2.y), vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv + d, vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv - d, vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv + vec2(d.x, -d.y), vec2(0.002), vec2(0.998))).rgb
        + texture(plate, clamp(uv + vec2(-d.x, d.y), vec2(0.002), vec2(0.998))).rgb) * 0.04;
    return c;
}

void main() {
    vec2 uv = qt_TexCoord0;
    vec2 dim = max(u.dimensions, vec2(2.0));
    vec2 halfSize = dim * 0.5;
    vec2 p = (uv - 0.5) * dim;
    float r = min(u.curve, min(halfSize.x, halfSize.y));

    float d = roundedRectSdf(p, halfSize, r);

    vec2 eps = vec2(1.0, 0.0);
    vec2 grad = vec2(
        roundedRectSdf(p + eps.xy, halfSize, r) - roundedRectSdf(p - eps.xy, halfSize, r),
        roundedRectSdf(p + eps.yx, halfSize, r) - roundedRectSdf(p - eps.yx, halfSize, r)
    );
    vec2 n = normalize(grad + vec2(0.0001));

    float rimWidth = max(10.0, min(26.0, r * 1.15));
    float edgeBand = 1.0 - smoothstep(0.0, rimWidth, abs(d));
    float refractPx = edgeBand * edgeBand * (4.5 + 7.0 * u.bend);
    vec2 refractUv = uv - (n * refractPx) / dim;

    vec2 blurStep = vec2(2.6 + 1.2 * (1.0 - edgeBand * 0.35)) / dim;
    float dispAmt = (0.75 + 1.15 * u.bend) * edgeBand * edgeBand;
    vec2 dispVec = (n * dispAmt) / dim;
    vec3 centerBlur = sampleFrost13(refractUv, blurStep);
    float rCh = texture(plate, clamp(refractUv + dispVec, vec2(0.002), vec2(0.998))).r;
    float bCh = texture(plate, clamp(refractUv - dispVec, vec2(0.002), vec2(0.998))).b;
    vec3 refracted = vec3(
        mix(centerBlur.r, rCh, 0.35 * edgeBand),
        centerBlur.g,
        mix(centerBlur.b, bCh, 0.35 * edgeBand)
    );

    float luma = dot(refracted, vec3(0.299, 0.587, 0.114));
    refracted = mix(vec3(luma), refracted, u.darkMode > 0.5 ? 1.18 : 1.12);

    vec3 fill = mix(refracted, u.frost.rgb, u.frost.a);

    float rimLine = 1.0 - smoothstep(0.15, 1.35, abs(d + 1.1));
    float topIncidence = clamp(dot(n, vec2(-0.38, -0.92)), -1.0, 1.0);
    float botIncidence = clamp(dot(n, vec2(0.32, 0.94)), 0.0, 1.0);
    float pointerDist = length((uv - u.pointer) * dim);
    float caustic = exp(-pointerDist / 96.0) * u.glint;

    float rimGain = u.darkMode > 0.5 ? 0.16 : 0.26;
    float bodySheen = (max(0.0, topIncidence) * (u.darkMode > 0.5 ? 0.040 : 0.052) + 0.006) * edgeBand;
    float specRim = (max(0.0, topIncidence) * rimGain + botIncidence * (rimGain * 0.30) + caustic * 0.24) * rimLine;
    fill += vec3(bodySheen + specRim + caustic * (u.darkMode > 0.5 ? 0.045 : 0.050));

    float bottomShade = botIncidence * rimLine * (u.darkMode > 0.5 ? 0.055 : 0.030);
    fill -= vec3(bottomShade);

    float alpha = (1.0 - smoothstep(-0.65, 0.35, d)) * u.qt_Opacity;
    fragColor = vec4(clamp(fill, 0.0, 1.0) * alpha, alpha);
}
