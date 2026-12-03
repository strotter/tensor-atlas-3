// ============================================================================
// MLP PLANET // Experimental Planetary Shaders
// Isolated GLSL shader suite for progressive cosmic-to-synaptic visualization
// ============================================================================

const NOISE_GLSL = /* glsl */ `
float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float noise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);

  float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
  float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash31(i + vec3(1.0, 1.0, 1.0));

  float nx00 = mix(n000, n100, f.x);
  float nx10 = mix(n010, n110, f.x);
  float nx01 = mix(n001, n101, f.x);
  float nx11 = mix(n011, n111, f.x);

  float nxy0 = mix(nx00, nx10, f.y);
  float nxy1 = mix(nx01, nx11, f.y);
  return mix(nxy0, nxy1, f.z);
}

float fbm3(vec3 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * noise3(p);
    p = p * 2.04 + vec3(17.1, 31.7, 11.3);
    a *= 0.5;
  }
  return v;
}
`;

export const COSMIC_BACKDROP_VERTEX = /* glsl */ `
precision highp float;
varying vec3 vDir;
void main() {
  vDir = normalize(position);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const COSMIC_BACKDROP_FRAGMENT = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec3 uHorizonColor;
uniform vec3 uAccentColor;
uniform float uApproach;
varying vec3 vDir;
${NOISE_GLSL}

void main() {
  vec3 d = normalize(vDir);
  float eq = exp(-abs(d.y) * 4.5);
  float n1 = fbm3(d * 3.4 + vec3(uTime * 0.008, 0.0, -uTime * 0.006));
  float n2 = fbm3(d * 7.2 - vec3(0.0, uTime * 0.01, 0.0));
  float nebula = smoothstep(0.32, 0.85, n1 * 0.68 + n2 * 0.32) * (0.35 + 0.65 * eq);

  // Delicate celestial coordinate meridian bands
  float lon = atan(d.z, d.x);
  float lat = asin(clamp(d.y, -1.0, 1.0));
  float latGrid = smoothstep(0.985, 0.998, cos(lat * 12.0));
  float lonGrid = smoothstep(0.992, 0.999, cos(lon * 16.0)) * smoothstep(0.98, 0.5, abs(d.y));
  float grid = (latGrid + lonGrid) * 0.075 * (1.0 - uApproach * 0.45);

  vec3 deepVoid = vec3(0.014, 0.022, 0.044);
  vec3 col = mix(deepVoid, uHorizonColor * 0.65, nebula * 0.72);
  col += uAccentColor * pow(nebula, 2.4) * 0.16 * eq;
  col += uAccentColor * grid;

  gl_FragColor = vec4(col, 1.0);
}
`;

export const PLANET_CRUST_VERTEX = /* glsl */ `
precision highp float;
uniform float uTime;
uniform float uMotionScale;
uniform float uDissolve;
uniform sampler2D uSurfaceTex;

varying vec3 vObjPos;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec2 vSphereUv;
varying vec4 vField;

void main() {
  vec3 dir = normalize(position);
  float u = atan(dir.z, dir.x) / 6.2831853 + 0.5;
  float v = asin(clamp(dir.y, -1.0, 1.0)) / 3.14159265 + 0.5;
  vec2 suv = vec2(fract(u + uTime * 0.008 * uMotionScale), v);
  vec4 field = texture2D(uSurfaceTex, suv);

  // Subtle tectonic elevation driven by real MLP saliency + delta energy
  float relief = (field.g * 0.16 + field.b * 0.14) * (1.0 - uDissolve * 0.35);
  // Gentle outward breathing as crust begins to part
  float expand = 1.0 + uDissolve * 0.08;
  vec3 displaced = position * expand + normal * relief;

  vec4 worldPosition = modelMatrix * vec4(displaced, 1.0);
  vObjPos = dir;
  vWorldPos = worldPosition.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  vSphereUv = suv;
  vField = field;

  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

export const PLANET_CRUST_FRAGMENT = /* glsl */ `
precision highp float;
uniform float uTime;
uniform float uMotionScale;
uniform float uDissolve;
uniform float uOpacity;
uniform float uSignalMode; // 0: activation, 1: weight, 2: delta
uniform sampler2D uSurfaceTex;

uniform vec3 uCrustDark;
uniform vec3 uCrustMid;
uniform vec3 uCrustHot;
uniform vec3 uDissolveEdge;
uniform vec3 uPosColor;
uniform vec3 uNegColor;
uniform vec3 uFlipColor;

varying vec3 vObjPos;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec2 vSphereUv;
varying vec4 vField;

${NOISE_GLSL}

void main() {
  if (uOpacity <= 0.005) discard;

  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(cameraPosition - vWorldPos);

  vec4 data = texture2D(uSurfaceTex, vSphereUv);
  float signedVal = data.r * 2.0 - 1.0; // [-1..+1]
  float saliency = data.g;              // [0..1]
  float deltaMag = data.b;              // [0..1]
  float totalEnergy = data.a;           // [0..1]

  float activeMetric = uSignalMode > 1.5
    ? deltaMag
    : (uSignalMode > 0.5 ? abs(signedVal) * 0.75 + saliency * 0.35 : saliency * 0.8 + abs(signedVal) * 0.3);

  // Seamless 3D tectonic noise on the sphere
  vec3 pNoise = vObjPos * 4.2 + vec3(uTime * 0.03 * uMotionScale, -uTime * 0.015 * uMotionScale, 0.0);
  float nA = fbm3(pNoise);
  float nB = fbm3(vObjPos * 9.5 - vec3(nA * 1.4));
  float ridge = 1.0 - abs(nB * 2.0 - 1.0);
  float veins = pow(clamp(ridge, 0.0, 1.0), 4.0);

  // Subtle 64 x 32 dimensional graticule etched onto the planet's mantle
  float lonLine = smoothstep(0.92, 0.99, abs(cos(vSphereUv.x * 64.0 * 3.14159265)));
  float latLine = smoothstep(0.92, 0.99, abs(cos(vSphereUv.y * 32.0 * 3.14159265)));
  float graticule = max(lonLine, latLine) * 0.22;

  // Continuous energy-ordered dissolve: quiet regions dissolve first, high-energy continents hold longest
  float dissolveField = clamp(activeMetric * 0.56 + nA * 0.36 + veins * 0.14, 0.0, 1.0);
  float cut = uDissolve * 1.12;
  float remain = dissolveField - cut;
  if (remain < -0.05) discard;

  float edgeFade = smoothstep(-0.05, 0.09, remain);
  float burnBand = exp(-pow(remain / 0.065, 2.0)) * smoothstep(0.02, 0.18, uDissolve);

  // Lighting
  vec3 keyDir = normalize(vec3(0.55, 0.65, 0.52));
  vec3 rimDir = normalize(vec3(-0.65, -0.25, -0.72));
  float ndl = max(dot(N, keyDir), 0.0);
  float fresnel = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 2.6);
  float spec = pow(max(dot(N, normalize(keyDir + V)), 0.0), 28.0);
  float rimLight = pow(max(dot(N, normalize(rimDir + V)), 0.0), 10.0);

  vec3 polCol = signedVal >= 0.0 ? uPosColor : uNegColor;
  vec3 baseSurface = mix(uCrustDark, uCrustMid, clamp(nA * 0.75 + activeMetric * 0.45, 0.0, 1.0));
  vec3 continentCol = mix(baseSurface, mix(uCrustHot, polCol, 0.55), smoothstep(0.28, 0.86, activeMetric));

  // Tectonic magma/plasma veins pulsing with MLP computational energy
  float veinPulse = 0.72 + 0.28 * sin(uTime * 2.1 * max(0.2, uMotionScale) + nA * 6.28);
  vec3 veinGlow = mix(polCol, uCrustHot, 0.45) * veins * (0.28 + 1.15 * activeMetric) * veinPulse;

  // Sign-flip / high-delta aurora fractures
  float deltaFlare = smoothstep(0.55, 0.95, deltaMag) * (0.35 + 0.65 * veins);
  vec3 color = continentCol * (0.26 + 0.82 * ndl);
  color += veinGlow;
  color += uFlipColor * deltaFlare * 0.55;
  color += mix(uCrustMid, uDissolveEdge, 0.5) * graticule * (0.35 + 0.65 * activeMetric + uDissolve * 0.8);
  color += vec3(0.75, 0.9, 1.0) * spec * (0.18 + 0.32 * (1.0 - activeMetric));
  color += uDissolveEdge * fresnel * (0.42 + 0.48 * totalEnergy + 0.55 * uDissolve);
  color += uCrustHot * rimLight * 0.22;

  // Incandescent plasma rim along the opening fracture front
  color += mix(uDissolveEdge, vec3(1.0, 0.95, 0.86), 0.45) * burnBand * 1.95;

  float alpha = edgeFade * uOpacity * (0.94 - uDissolve * 0.22 + fresnel * 0.25 + burnBand * 0.4);
  gl_FragColor = vec4(color, clamp(alpha, 0.0, 1.0));
}
`;

export const ATMOSPHERE_HALO_VERTEX = /* glsl */ `
precision highp float;
varying vec3 vWorldNormal;
varying vec3 vWorldPos;
varying vec3 vObjDir;

void main() {
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  vWorldPos = worldPosition.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  vObjDir = normalize(position);
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

export const ATMOSPHERE_HALO_FRAGMENT = /* glsl */ `
precision highp float;
uniform float uTime;
uniform float uMotionScale;
uniform float uIntensity;
uniform float uActivity;
uniform vec3 uInnerColor;
uniform vec3 uOuterColor;

varying vec3 vWorldNormal;
varying vec3 vWorldPos;
varying vec3 vObjDir;

void main() {
  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(cameraPosition - vWorldPos);
  // Rendered on BackSide so limb faces softly toward camera at edges
  float rim = clamp(1.0 - abs(dot(N, V)), 0.0, 1.0);
  float glow = pow(rim, 2.35) * 0.85 + pow(rim, 5.2) * 0.65;

  float aurora = 0.85 + 0.15 * sin(vObjDir.y * 8.0 + atan(vObjDir.z, vObjDir.x) * 3.0 - uTime * 1.1 * uMotionScale);
  vec3 col = mix(uOuterColor, uInnerColor, pow(rim, 1.5)) * aurora;
  float alpha = glow * uIntensity * (0.42 + 0.38 * uActivity);
  gl_FragColor = vec4(col * alpha * 1.35, clamp(alpha, 0.0, 0.9));
}
`;

export const NODE_CORE_VERTEX = /* glsl */ `
precision highp float;
// x: magnitude [0..1], y: signed [-1..1], z: gate/delta [0..1], w: flip/special [0..1]
attribute vec4 aNodeEnergy;
// x: nodeIndex, y: stage (0=in,1=hid,2=out), z: highlight (0=dim,1=norm,2=focus), w: phase
attribute vec4 aNodeMeta;

uniform float uTime;
uniform float uMotionScale;
uniform float uReveal;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec3 vLocalPos;
varying vec4 vEnergy;
varying vec4 vMeta;

void main() {
  float pulse = 1.0 + sin(uTime * 2.6 * max(0.2, uMotionScale) + aNodeMeta.w * 6.28318) * 0.06 * aNodeEnergy.x;
  float focusBoost = aNodeMeta.z > 1.5 ? 1.42 : (aNodeMeta.z < 0.5 ? 0.72 : 1.0);
  vec3 scaledPos = position * pulse * focusBoost * max(0.001, uReveal);

  vec4 worldPos = modelMatrix * instanceMatrix * vec4(scaledPos, 1.0);
  mat3 normalMat = mat3(modelMatrix) * mat3(instanceMatrix);

  vWorldPos = worldPos.xyz;
  vWorldNormal = normalize(normalMat * normal);
  vLocalPos = position;
  vEnergy = aNodeEnergy;
  vMeta = aNodeMeta;

  gl_Position = projectionMatrix * viewMatrix * worldPos;
}
`;

export const NODE_CORE_FRAGMENT = /* glsl */ `
precision highp float;
uniform float uTime;
uniform float uMotionScale;
uniform float uReveal;
uniform vec3 uPosColor;
uniform vec3 uNegColor;
uniform vec3 uFlipColor;
uniform vec3 uDormantColor;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec3 vLocalPos;
varying vec4 vEnergy;
varying vec4 vMeta;

void main() {
  if (uReveal <= 0.01) discard;

  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 keyDir = normalize(vec3(0.45, 0.8, 0.35));

  float ndl = max(dot(N, keyDir), 0.0);
  float fresnel = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 2.1);
  float spec = pow(max(dot(N, normalize(keyDir + V)), 0.0), 22.0);

  float mag = clamp(vEnergy.x, 0.0, 1.0);
  float sgn = vEnergy.y;
  float gate = clamp(vEnergy.z, 0.0, 1.0);
  float flip = clamp(vEnergy.w, 0.0, 1.0);
  float stage = vMeta.y;
  float focusState = vMeta.z;

  vec3 polCol = sgn >= 0.0 ? uPosColor : uNegColor;
  // Hidden neurons modulate strongly by GELU gate openness: silenced units retreat to deep indigo
  float activity = stage > 0.5 && stage < 1.5
    ? clamp(mag * 0.65 + gate * 0.5, 0.0, 1.0)
    : clamp(0.18 + mag * 0.82, 0.0, 1.0);

  vec3 base = mix(uDormantColor, polCol, smoothstep(0.08, 0.82, activity));
  vec3 col = base * (0.42 + 0.64 * ndl);

  // Inner crystalline core radiance
  col += polCol * (0.25 + 0.65 * mag) * (0.4 + 0.6 * fresnel);
  col += vec3(1.0, 0.96, 0.9) * spec * (0.3 + 0.55 * activity);

  // GELU gate iris shimmer on hidden neurons
  if (stage > 0.5 && stage < 1.5) {
    float eqBand = exp(-abs(vLocalPos.y) * 5.0);
    col += mix(uPosColor, vec3(1.0), 0.35) * eqBand * gate * 0.55;
  }

  // Sign-flip halo
  if (flip > 0.08) {
    float fPulse = 0.65 + 0.35 * sin(uTime * 4.2 * max(0.3, uMotionScale) + vMeta.w * 12.0);
    col = mix(col, uFlipColor, clamp(flip * 0.72 * (0.4 + 0.6 * fresnel), 0.0, 0.85) * fPulse);
  }

  float alpha = uReveal * (0.58 + 0.42 * activity);
  if (focusState < 0.5) {
    col *= 0.34;
    alpha *= 0.48;
  } else if (focusState > 1.5) {
    col = mix(col, vec3(0.95, 0.98, 1.0), 0.25 + fresnel * 0.55);
    alpha = 1.0;
  }

  gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
}
`;

export const SYNAPTIC_FILAMENT_VERTEX = /* glsl */ `
precision highp float;

attribute vec3 aStart;
attribute vec3 aControl;
attribute vec3 aEnd;
attribute float aT;
// x: relevance [0..1], y: signedStrength [-1..1], z: signFlip [0/1], w: phase
attribute vec4 aEdgeData;
// x: stage (0=in->hid, 1=hid->out), y: srcIndex, z: dstIndex
attribute vec3 aEdgeIds;

uniform float uTime;
uniform float uMotionScale;
uniform float uRadialScale;
uniform float uFilamentMode; // 0: geodesic-arc, 1: crystalline-chord, 2: orbital-stream
uniform float uFocusStage;   // -1 none, 0 input, 1 hidden, 2 output
uniform float uFocusIndex;

varying float vT;
varying float vRelevance;
varying float vSigned;
varying float vFlip;
varying float vPhase;
varying float vStage;
varying float vFocusMatch;

void main() {
  float t = aT;
  float omt = 1.0 - t;
  vec3 pStart = aStart * uRadialScale;
  vec3 pCtrl = aControl * uRadialScale;
  vec3 pEnd = aEnd * uRadialScale;

  // Quadratic Bezier geodesic arc vs straight crystalline chord
  vec3 bezierPos = omt * omt * pStart + 2.0 * omt * t * pCtrl + t * t * pEnd;
  vec3 chordPos = mix(pStart, pEnd, t);

  vec3 finalPos = bezierPos;
  if (uFilamentMode > 0.5 && uFilamentMode < 1.5) {
    finalPos = mix(chordPos, bezierPos, 0.14);
  } else if (uFilamentMode >= 1.5) {
    // Orbital stream: spiral helicoid around the geodesic curve
    vec3 tangent = normalize(pEnd - pStart + vec3(1e-5));
    vec3 refUp = abs(tangent.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 perpA = normalize(cross(tangent, refUp));
    vec3 perpB = normalize(cross(tangent, perpA));
    float env = sin(t * 3.14159265);
    float ang = t * 12.56637 + aEdgeData.w * 6.28318 - uTime * 1.6 * uMotionScale;
    float amp = 0.24 * uRadialScale * env * (0.4 + 0.6 * aEdgeData.x);
    finalPos = bezierPos + (perpA * cos(ang) + perpB * sin(ang)) * amp;
  }

  // Exact GPU focus matching against hovered/selected node
  float matchFlag = 0.0;
  if (uFocusStage >= -0.5) {
    if (uFocusStage < 0.5) {
      // Input node focused: match stage 0 where srcIndex == uFocusIndex
      if (aEdgeIds.x < 0.5 && abs(aEdgeIds.y - uFocusIndex) < 0.5) matchFlag = 1.0;
    } else if (uFocusStage < 1.5) {
      // Hidden neuron focused: match incoming (stage 0 dst) OR outgoing (stage 1 src)
      if ((aEdgeIds.x < 0.5 && abs(aEdgeIds.z - uFocusIndex) < 0.5) ||
          (aEdgeIds.x > 0.5 && abs(aEdgeIds.y - uFocusIndex) < 0.5)) {
        matchFlag = 1.0;
      }
    } else {
      // Output node focused: match stage 1 where dstIndex == uFocusIndex
      if (aEdgeIds.x > 0.5 && abs(aEdgeIds.z - uFocusIndex) < 0.5) matchFlag = 1.0;
    }
  }

  vT = t;
  vRelevance = aEdgeData.x;
  vSigned = aEdgeData.y;
  vFlip = aEdgeData.z;
  vPhase = aEdgeData.w;
  vStage = aEdgeIds.x;
  vFocusMatch = matchFlag;

  gl_Position = projectionMatrix * modelViewMatrix * vec4(finalPos, 1.0);
}
`;

export const SYNAPTIC_FILAMENT_FRAGMENT = /* glsl */ `
precision highp float;

uniform float uTime;
uniform float uMotionScale;
uniform float uFilamentReveal;
uniform float uRelevanceCutoff;
uniform float uHasFocus;
uniform vec3 uPosColor;
uniform vec3 uNegColor;
uniform vec3 uFlipColor;

varying float vT;
varying float vRelevance;
varying float vSigned;
varying float vFlip;
varying float vPhase;
varying float vStage;
varying float vFocusMatch;

void main() {
  if (uFilamentReveal <= 0.005) discard;

  // Focused node relaxes cutoff so its full receptive/projective fan becomes legible
  float cutoff = (uHasFocus > 0.5 && vFocusMatch > 0.5)
    ? uRelevanceCutoff * 0.35
    : uRelevanceCutoff;

  float relMask = smoothstep(cutoff - 0.07, cutoff + 0.09, vRelevance);
  if (relMask <= 0.005) discard;

  vec3 baseCol = vSigned >= 0.0 ? uPosColor : uNegColor;
  if (vFlip > 0.5) {
    baseCol = mix(baseCol, uFlipColor, 0.65);
  }

  // Directional traveling computational pulse: Input (t=0) -> Hidden -> Output (t=1)
  float speed = (1.35 + vRelevance * 1.8) * max(0.05, uMotionScale);
  float phaseShift = vStage * 0.45 + vPhase * 6.28318;
  float wave = 0.5 + 0.5 * sin(vT * 12.56637 - uTime * speed * 2.4 + phaseShift);
  float packet = pow(wave, 5.5);

  // Soft taper near endpoints so junctions don't over-blow additive blending
  float endTaper = smoothstep(0.0, 0.10, vT) * smoothstep(1.0, 0.90, vT);

  float focusScale = 1.0;
  if (uHasFocus > 0.5) {
    focusScale = vFocusMatch > 0.5 ? 2.15 : 0.09;
  }

  vec3 col = baseCol * (0.48 + 0.72 * vRelevance) + mix(baseCol, vec3(1.0, 0.97, 0.92), 0.55) * packet * 1.15;
  float alpha = uFilamentReveal * relMask * (0.09 + 0.46 * pow(vRelevance, 1.35) + 0.34 * packet * vRelevance) * endTaper * focusScale;

  gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.95));
}
`;

export const CORE_SINGULARITY_VERTEX = /* glsl */ `
precision highp float;
varying vec3 vObjPos;
varying vec3 vWorldNormal;
varying vec3 vWorldPos;

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vObjPos = normalize(position);
  vWorldPos = wp.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const CORE_SINGULARITY_FRAGMENT = /* glsl */ `
precision highp float;
uniform float uTime;
uniform float uMotionScale;
uniform float uIntensity;
uniform float uEnergy;
uniform vec3 uColorA;
uniform vec3 uColorB;

varying vec3 vObjPos;
varying vec3 vWorldNormal;
varying vec3 vWorldPos;

${NOISE_GLSL}

void main() {
  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(cameraPosition - vWorldPos);
  float fres = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 2.2);

  float n = fbm3(vObjPos * 5.0 + vec3(uTime * 0.45 * max(0.2, uMotionScale), -uTime * 0.3, uTime * 0.25));
  float bands = 0.5 + 0.5 * sin(n * 11.0 - uTime * 2.2 * max(0.2, uMotionScale));
  vec3 col = mix(uColorA, uColorB, bands);
  col = mix(col, vec3(1.0, 0.98, 0.94), fres * 0.6 + pow(bands, 4.0) * 0.35);

  float glow = (0.55 + 0.65 * uEnergy) * uIntensity;
  gl_FragColor = vec4(col * glow, clamp(0.72 + fres * 0.28, 0.0, 1.0));
}
`;

export const WEIGHT_SHARD_VERTEX = /* glsl */ `
precision highp float;
// x: relevance [0..1], y: signed [-1..1], z: signFlip [0/1], w: highlight (0=dim,1=norm,2=sel)
attribute vec4 aShardData;
attribute vec3 aBasePos;

uniform float uReveal;
uniform float uRelevanceCutoff;
uniform float uRadialScale;
uniform float uTime;
uniform float uMotionScale;

varying vec3 vWorldNormal;
varying vec3 vWorldPos;
varying vec4 vShardData;
varying float vVisible;

void main() {
  float rel = aShardData.x;
  float hi = aShardData.w;
  float cut = hi > 1.5 ? uRelevanceCutoff * 0.25 : uRelevanceCutoff * 0.85;
  float vis = uReveal * smoothstep(cut - 0.06, cut + 0.08, rel);

  float spin = uTime * 1.1 * max(0.2, uMotionScale) + rel * 6.28318;
  float cs = cos(spin);
  float sn = sin(spin);
  vec3 p = position;
  p.xz = mat2(cs, -sn, sn, cs) * p.xz;

  float s = vis * (0.48 + 0.78 * rel) * (hi > 1.5 ? 1.85 : (hi < 0.5 ? 0.55 : 1.0));
  vec3 localOffset = aBasePos * uRadialScale + p * max(0.0001, s);
  vec4 wp = modelMatrix * vec4(localOffset, 1.0);

  vWorldPos = wp.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * vec3(normal.x * cs - normal.z * sn, normal.y, normal.x * sn + normal.z * cs));
  vShardData = aShardData;
  vVisible = vis;

  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

export const WEIGHT_SHARD_FRAGMENT = /* glsl */ `
precision highp float;
uniform vec3 uPosColor;
uniform vec3 uNegColor;
uniform vec3 uFlipColor;

varying vec3 vWorldNormal;
varying vec3 vWorldPos;
varying vec4 vShardData;
varying float vVisible;

void main() {
  if (vVisible <= 0.02) discard;

  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 L = normalize(vec3(0.4, 0.85, 0.35));

  float ndl = max(dot(N, L), 0.0);
  float fres = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 2.0);
  float spec = pow(max(dot(N, normalize(L + V)), 0.0), 24.0);

  vec3 base = vShardData.y >= 0.0 ? uPosColor : uNegColor;
  if (vShardData.z > 0.5) base = mix(base, uFlipColor, 0.75);

  vec3 col = base * (0.52 + 0.58 * ndl) + vec3(1.0) * spec * 0.55 + base * fres * 0.45;
  float alpha = vVisible * (0.55 + 0.45 * vShardData.x);
  if (vShardData.w < 0.5) {
    col *= 0.3;
    alpha *= 0.3;
  } else if (vShardData.w > 1.5) {
    col = mix(col, vec3(1.0, 0.98, 0.88), 0.48);
    alpha = 1.0;
  }

  gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
}
`;

export const PLANETARY_GLSL_SOURCE = [
  '// ============================================================================',
  '// TENSOR ATLAS // EXPERIMENTAL MLP PLANET SHADER SUITE',
  '// 1. Data-Driven Photosphere Crust with Energy-Ordered Voronoi Dissolve',
  '// 2. Volumetric Atmospheric Fresnel Halo',
  '// 3. Instanced Dimensional Node Cores (Input 32 / Hidden GELU 64 / Output 32)',
  '// 4. GPU-Curved Synaptic Filaments with Relevance-Gated LOD & Signal Pulses',
  '// 5. Scalar Weight Crystal Manifold (4,096 individual MLP parameters)',
  '// ============================================================================',
  '',
  '// --- [1] PLANETARY CRUST (VERTEX) ---',
  PLANET_CRUST_VERTEX.trim(),
  '',
  '// --- [1] PLANETARY CRUST (FRAGMENT) ---',
  PLANET_CRUST_FRAGMENT.trim(),
  '',
  '// --- [2] SYNAPTIC FILAMENTS (VERTEX) ---',
  SYNAPTIC_FILAMENT_VERTEX.trim(),
  '',
  '// --- [2] SYNAPTIC FILAMENTS (FRAGMENT) ---',
  SYNAPTIC_FILAMENT_FRAGMENT.trim(),
  '',
  '// --- [3] DIMENSIONAL NODE CORES (FRAGMENT) ---',
  NODE_CORE_FRAGMENT.trim(),
].join('\n');
