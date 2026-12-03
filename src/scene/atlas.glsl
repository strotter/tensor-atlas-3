// ============================================================================
// TENSOR ATLAS // atlas.glsl
// Temporal visual language for neural network parameter evolution (State A -> B)
//
// Vertex deformation modes (uDeformMode):
//   0: relief         - Interpolated state magnitude + bipolar Δ rise/recess + zero-crossing pinch
//   1: bipolar-delta  - Pure signed B - A sculptural extrusion above/below zero datum
//   2: state-height   - Pure interpolated parameter state w(t) topographic terrain
//
// Fragment shader modes (uShadeMode):
//   0: delta-flow      - Diverging signed change (cyan -Δ / slate / amber +Δ) + flow waves + flip beacon
//   1: state-echo      - Current interpolated value w(t) hypsometric state + temporal change rim aura
//   2: sign-crossing   - Growth/decay vs vivid crimson (+->-) & violet (-->+) sign reversals over X-ray glass
//   3: coherence-field - Spatially coherent jade/gold ribbons vs sparse incandescent coral-red spikes
//   4: tensor-energy   - Cross-tensor update magnitude plasma ramp + local activity relief
// ============================================================================

#pragma vertex
precision highp float;

attribute vec3 aFromPos;
attribute vec4 aFromRot;
attribute vec3 aFromScale;

attribute vec3 aToPos;
attribute vec4 aToRot;
attribute vec3 aToScale;

// x: valA, y: valB, z: delta (B - A), w: absDelta (|B - A|)
attribute vec4 aTemporal;
// x: signFlip (0/1), y: crossingT (-1 or 0..1), z: spatial coherence [0..1], w: tensorRelDelta [0..1]
attribute vec4 aDynamics;
// x: layerIndex (-1..numLayers), y: groupId (0=emb,1=ln,2=attn,3=mlp), z: globalIndex, w: localConcentration
attribute vec4 aMeta;

uniform float uMorph;
uniform float uTime;
uniform float uAlpha;          // 0.0 = State A -> 1.0 = State B
uniform float uDirection;      // +1.0 forward (A->B), -1.0 reverse (B->A)
uniform float uDeltaScale;     // reference scale for |Δ| normalization
uniform float uValScale;       // reference scale for |w| normalization
uniform float uIsIdentical;    // 1.0 when B === A everywhere
uniform float uNumLayers;
uniform int uDeformMode;
uniform float uSelectedId;
uniform float uHoveredId;
uniform float uFocusedLayer;   // -99.0 unfocused, else exact layerIndex
uniform float uCurtainShimmer;
uniform float uIsScatter;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec3 vLocalPos;
varying vec2 vUv;
varying vec4 vTemporal;
varying vec4 vDynamics;
varying vec4 vMeta;
varying float vCurrentVal;
varying float vNormDelta;
varying float vFlipProximity;
varying float vHeightField;
varying float vSelected;
varying float vHovered;
varying float vDimmed;

vec4 quatNlerp(vec4 q0, vec4 q1, float t) {
  float d = dot(q0, q1);
  vec4 q1Adj = d < 0.0 ? -q1 : q1;
  return normalize(mix(q0, q1Adj, t));
}

vec3 applyQuat(vec4 q, vec3 v) {
  vec3 t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

void main() {
  // Stagger layout morph smoothly from embedding (-1) through blocks to output (numLayers)
  float layerNorm = clamp((aMeta.x + 1.0) / max(1.0, uNumLayers + 1.0), 0.0, 1.0);
  float delay = layerNorm * 0.2;
  float span = 0.8;
  float tMorph = smoothstep(delay, delay + span, clamp(uMorph, 0.0, 1.0));

  vec3 pos = mix(aFromPos, aToPos, tMorph);
  vec4 rot = quatNlerp(aFromRot, aToRot, tMorph);
  vec3 scl = mix(aFromScale, aToScale, tMorph);

  // Subtle parabolic arc during layout morph transitions
  float morphArc = sin(tMorph * 3.14159265) * 0.9;
  pos.y += morphArc;

  // Exact per-element temporal state at current scrub alpha
  float alpha = clamp(uAlpha, 0.0, 1.0);
  float valA = aTemporal.x;
  float valB = aTemporal.y;
  float delta = aTemporal.z;
  float absDelta = aTemporal.w;
  float curVal = mix(valA, valB, alpha);

  float isLN = 1.0 - step(0.5, abs(aMeta.y - 1.0));
  // LayerNorm weights center near 1.0, so measure deviation for balanced sculptural relief
  float effVal = isLN > 0.5 ? abs(curVal - 1.0) * 1.45 + 0.14 : abs(curVal);
  float normVal = clamp(log(1.0 + (effVal / max(0.05, uValScale)) * 2.4) / log(3.4), 0.0, 1.45);

  float rawRatio = (uIsIdentical > 0.5 || uDeltaScale <= 1e-7) ? 0.0 : (absDelta / uDeltaScale);
  // Gentle true-amplitude damping so ultra-tiny noise stays visually delicate rather than maxing out
  float trueTone = clamp(absDelta / 0.042, 0.35, 1.0);
  float normDelta = rawRatio <= 1e-6 ? 0.0 : clamp(log(1.0 + rawRatio * 2.8) / log(3.8), 0.0, 1.4) * trueTone;

  // Zero-crossing proximity pulse: peaks at 1.0 right as alpha passes through crossingT
  float signFlip = aDynamics.x;
  float crossingT = aDynamics.y;
  float flipProx = 0.0;
  if (signFlip > 0.5 && crossingT >= 0.0) {
    float distT = abs(alpha - crossingT);
    flipProx = exp(-distT * distT * 75.0);
  }

  float coherence = aDynamics.z;

  // Temporal geometry deformation along each prism's local relief axis (+Y)
  float heightScale = scl.y; // layout-provided unit relief multiplier
  float finalH = 0.12;
  float yOffset = 0.0;
  float xzScale = 1.0;

  if (uIsScatter > 0.5) {
    // Phase-space scatter crystals: scale subtly with current activity & flip pulse
    float crystalS = scl.x * (0.85 + normDelta * 0.45 + flipProx * 0.55);
    scl = vec3(crystalS, crystalS, crystalS);
    finalH = crystalS;
  } else {
    // Transition envelope: subtle progress response from A (0) -> B (1)
    float deltaAmt = normDelta * (0.28 + 0.72 * alpha);
    float signedDeltaLift = sign(delta) * normDelta;

    if (uDeformMode == 0) {
      // MODE 0: RELIEF (Interpolated state terrain + bipolar delta lift/recess)
      float baseH = (0.09 + normVal * 0.65 + deltaAmt * 0.92) * heightScale;
      // Zero-crossing brief pinch & bloom as element crosses 0
      float pinch = 1.0 - flipProx * 0.42;
      finalH = max(0.05 * heightScale, baseH * pinch);
      // Rising parameters elevate above datum; falling parameters recess smoothly below
      float bipolarShift = signedDeltaLift * (0.18 + 0.56 * alpha) * heightScale;
      yOffset = finalH * 0.5 + bipolarShift;
      // Slight lateral bloom at peak zero-crossing flash
      xzScale = 1.0 + flipProx * 0.16;
    } else if (uDeformMode == 1) {
      // MODE 1: BIPOLAR-DELTA (Pure signed B - A extrusion from flat zero datum)
      // At alpha=0 we still show a whisper (0.14) of the upcoming change; at alpha=1 full amplitude; identical=flat!
      float progressGain = 0.12 + 0.88 * alpha;
      float extrude = normDelta * progressGain * 1.85 * heightScale;
      finalH = max(0.032 * heightScale, extrude);
      // Positive Δ extrudes UP (+Y), negative Δ extrudes DOWN (-Y), Δ=0 stays paper-thin at datum
      float sgn = absDelta <= 1e-6 ? 0.0 : (delta >= 0.0 ? 1.0 : -1.0);
      yOffset = sgn * (finalH * 0.5);
      xzScale = 1.0 + flipProx * 0.14;
    } else {
      // MODE 2: STATE-HEIGHT (Pure interpolated w(t) signed landscape)
      float sVal = isLN > 0.5 ? (curVal - 1.0) : curVal;
      float signedNorm = sign(sVal) * clamp(log(1.0 + (abs(sVal) / max(0.05, uValScale)) * 2.5) / log(3.5), 0.0, 1.35);
      float h = max(0.05 * heightScale, abs(signedNorm) * 1.45 * heightScale);
      finalH = h;
      yOffset = sign(sVal) * (h * 0.5);
      xzScale = 1.0 + normDelta * 0.08 * sin(alpha * 3.14159265);
    }

    // Subtle coherent ripple shimmer in curtain layout
    if (uCurtainShimmer > 0.5) {
      float wave = sin(uTime * 1.5 * uDirection + pos.y * 0.55 + pos.x * 0.35) * 0.12 * (0.25 + coherence * 0.75);
      yOffset += wave;
    }

    scl = vec3(scl.x * xzScale, finalH, scl.z * xzScale);
  }

  float isSel = 1.0 - step(0.5, abs(aMeta.z - uSelectedId));
  float isHov = 1.0 - step(0.5, abs(aMeta.z - uHoveredId));

  // Crisp tactile lift on selected / hovered element
  float popXZ = 1.0 + isSel * 0.28 + isHov * 0.16;
  float popY = 1.0 + isSel * 0.15 + isHov * 0.08;
  scl *= vec3(popXZ, popY, popXZ);

  vec3 localScaled = position * scl;
  localScaled.y += yOffset;
  vec3 rotated = applyQuat(rot, localScaled);
  vec3 worldPosition = pos + rotated;
  vec3 worldNormal = normalize(applyQuat(rot, normal));

  // Metadata-driven layer focus dimming
  float focused = step(-2.0, uFocusedLayer);
  float matchesLayer = 1.0 - step(0.5, abs(aMeta.x - uFocusedLayer));
  vDimmed = focused * (1.0 - matchesLayer);

  vWorldPos = worldPosition;
  vWorldNormal = worldNormal;
  vLocalPos = position;
  vUv = uv;
  vTemporal = aTemporal;
  vDynamics = aDynamics;
  vMeta = aMeta;
  vCurrentVal = curVal;
  vNormDelta = normDelta;
  vFlipProximity = flipProx;
  vHeightField = clamp(finalH / max(0.01, heightScale), 0.0, 2.5);
  vSelected = isSel;
  vHovered = isHov;

  gl_Position = projectionMatrix * viewMatrix * vec4(worldPosition, 1.0);
}

#pragma fragment
precision highp float;

uniform float uTime;
uniform float uAlpha;
uniform float uDirection;
uniform float uValScale;
uniform float uIsIdentical;
uniform int uShadeMode;
uniform float uContours;
uniform float uCurtainShimmer;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec3 vLocalPos;
varying vec2 vUv;
varying vec4 vTemporal;
varying vec4 vDynamics;
varying vec4 vMeta;
varying float vCurrentVal;
varying float vNormDelta;
varying float vFlipProximity;
varying float vHeightField;
varying float vSelected;
varying float vHovered;
varying float vDimmed;

// Scientific plasma-inspired energy ramp for cross-tensor update magnitude
vec3 energyRamp(float t) {
  float x = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.045, 0.065, 0.135); // dormant deep slate-indigo
  vec3 c1 = vec3(0.190, 0.110, 0.420); // royal indigo
  vec3 c2 = vec3(0.560, 0.145, 0.510); // plum magenta
  vec3 c3 = vec3(0.920, 0.390, 0.165); // solar tangerine
  vec3 c4 = vec3(1.000, 0.855, 0.340); // luminous gold

  if (x < 0.25) return mix(c0, c1, x / 0.25);
  if (x < 0.50) return mix(c1, c2, (x - 0.25) / 0.25);
  if (x < 0.78) return mix(c2, c3, (x - 0.50) / 0.28);
  return mix(c3, c4, (x - 0.78) / 0.22);
}

// Anti-aliased procedural contour lines using screen-space derivatives
float contourMask(float fieldVal, float density, float thickness) {
  if (density < 0.5) return 0.0;
  float scaled = fieldVal * density;
  float dist = abs(fract(scaled - 0.5) - 0.5);
  float fw = max(fwidth(scaled), 0.0008);
  return 1.0 - smoothstep(thickness * fw, (thickness + 1.15) * fw, dist);
}

// Crisp per-element facet border mask
float tileEdgeMask(vec2 uv, float widthPx) {
  vec2 d = min(uv, 1.0 - uv);
  vec2 fw = max(fwidth(uv), vec2(0.002));
  vec2 edge = 1.0 - smoothstep(fw * widthPx, fw * (widthPx + 1.2), d);
  return max(edge.x, edge.y);
}

void main() {
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 geomN = normalize(vWorldNormal);
  vec3 dCross = cross(dFdx(vWorldPos), dFdy(vWorldPos));
  vec3 flatN = length(dCross) > 1e-6 ? normalize(dCross) : geomN;
  vec3 N = normalize(mix(geomN, flatN, 0.6));
  if (!gl_FrontFacing) N = -N;

  vec3 keyDir = normalize(vec3(0.48, 0.82, 0.34));
  vec3 rimDir = normalize(vec3(-0.62, 0.40, -0.66));
  float ndl = max(dot(N, keyDir), 0.0);
  float rim = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 2.5);
  float halfSpec = pow(max(dot(N, normalize(keyDir + V)), 0.0), 26.0);
  float rimSpec = pow(max(dot(N, normalize(rimDir + V)), 0.0), 16.0);

  float valA = vTemporal.x;
  float valB = vTemporal.y;
  float delta = vTemporal.z;
  float absDelta = vTemporal.w;

  float signFlip = vDynamics.x;
  float coherence = vDynamics.z;
  float tensorEnergy = vDynamics.w;
  float groupId = vMeta.y;
  float localConc = vMeta.w;

  float edge = tileEdgeMask(vUv, 0.72);
  float localY = clamp(vLocalPos.y + 0.5, 0.0, 1.0);
  float isTopCap = step(0.46, vLocalPos.y);
  float isSide = 1.0 - step(0.46, abs(vLocalPos.y));

  float isLN = 1.0 - step(0.5, abs(groupId - 1.0));
  float signedState = isLN > 0.5 ? (vCurrentVal - 1.0) : vCurrentVal;
  float stateNorm = sign(signedState) * clamp(log(1.0 + (abs(signedState) / max(0.05, uValScale)) * 2.5) / log(3.5), 0.0, 1.0);
  float activeMask = uIsIdentical > 0.5 ? 0.0 : smoothstep(0.02, 0.14, vNormDelta);

  vec3 color = vec3(0.0);
  float alpha = 1.0;

  if (uShadeMode == 0) {
    // ------------------------------------------------------------------------
    // MODE 0: DELTA-FLOW (Signed Change B-A + State Context + Flow + Flip Beacon)
    // ------------------------------------------------------------------------
    // Calm base slate softly tinted by current parameter state w(t) so unchanged tensors stay legible
    vec3 quietNeg = vec3(0.068, 0.110, 0.165);
    vec3 quietZero = vec3(0.088, 0.105, 0.135);
    vec3 quietPos = vec3(0.155, 0.125, 0.095);
    vec3 quietCol = stateNorm < 0.0
      ? mix(quietZero, quietNeg, -stateNorm * 0.85)
      : mix(quietZero, quietPos, stateNorm * 0.85);

    // Vivid diverging signed change palette: electric cyan (-Δ) vs luminous amber-gold (+Δ)
    float mag = clamp(vNormDelta, 0.0, 1.0);
    vec3 negMid = vec3(0.04, 0.44, 0.68);
    vec3 negPeak = vec3(0.14, 0.90, 1.00);
    vec3 posMid = vec3(0.76, 0.34, 0.08);
    vec3 posPeak = vec3(1.00, 0.78, 0.22);

    vec3 deltaCol = delta < 0.0
      ? (mag < 0.5 ? mix(quietCol, negMid, mag * 2.0) : mix(negMid, negPeak, (mag - 0.5) * 2.0))
      : (mag < 0.5 ? mix(quietCol, posMid, mag * 2.0) : mix(posMid, posPeak, (mag - 0.5) * 2.0));

    vec3 baseCol = mix(quietCol, deltaCol, activeMask);

    // Directional flow bands along prism sides: travel UP for +Δ, DOWN for -Δ, reverse with uDirection
    float flowSign = (delta >= 0.0 ? 1.0 : -1.0) * uDirection;
    float flowWave = sin((localY * 14.0 - uTime * 3.8 * flowSign) + vMeta.z * 0.002) * 0.5 + 0.5;
    float flowBand = smoothstep(0.68, 0.96, flowWave) * isSide * activeMask * mag;

    // Coherent specular wave across neighboring elements when coherence is high
    float cohWave = sin(vWorldPos.x * 0.75 + vWorldPos.z * 0.75 - uTime * 2.1 * uDirection) * 0.5 + 0.5;
    float cohSheen = coherence * activeMask * (0.28 + 0.72 * cohWave);

    float lit = 0.50 + 0.52 * ndl + 0.14 * rim;
    color = baseCol * lit;
    color += deltaCol * flowBand * 0.34;
    color += vec3(0.55, 0.82, 0.95) * halfSpec * (0.18 + 0.48 * cohSheen);

    // Topographic contours on active relief
    float topoField = vHeightField * (0.3 + 0.7 * localY);
    float cMask = contourMask(topoField, uContours * 0.55, 0.6);
    color = mix(color, color * 0.58, cMask * 0.42 * (0.25 + 0.75 * activeMask));
    color = mix(color, color * 0.62, edge * 0.36);

    // Sign-reversal beacon: crisp magenta crown + brilliant flash when scrubbing past zero crossing
    if (signFlip > 0.5 && uIsIdentical < 0.5) {
      vec3 flipMagenta = vec3(1.00, 0.18, 0.82);
      float staticCrown = (isTopCap * 0.25 + edge * 0.55) * 0.72;
      color = mix(color, flipMagenta, clamp(staticCrown + vFlipProximity * 0.88, 0.0, 0.95));
      color += vec3(1.0, 0.72, 0.96) * vFlipProximity * (0.55 + 0.45 * rim);
    }
  } else if (uShadeMode == 1) {
    // ------------------------------------------------------------------------
    // MODE 1: STATE-ECHO (Current Interpolated w(t) + Temporal Change Aura)
    // ------------------------------------------------------------------------
    vec3 negDeep = vec3(0.04, 0.26, 0.44);
    vec3 negBright = vec3(0.14, 0.78, 0.92);
    vec3 zeroNeutral = vec3(0.10, 0.12, 0.16);
    vec3 posDeep = vec3(0.44, 0.24, 0.08);
    vec3 posBright = vec3(0.98, 0.78, 0.34);

    float s = stateNorm;
    vec3 stateCol;
    if (s < 0.0) {
      float a = -s;
      stateCol = a < 0.45 ? mix(zeroNeutral, negDeep, a / 0.45) : mix(negDeep, negBright, (a - 0.45) / 0.55);
    } else {
      float a = s;
      stateCol = a < 0.45 ? mix(zeroNeutral, posDeep, a / 0.45) : mix(posDeep, posBright, (a - 0.45) / 0.55);
    }

    color = stateCol * (0.52 + 0.52 * ndl) + vec3(0.22) * halfSpec * 0.32;

    // Zero-state hairline + hypsometric contours
    float zeroBand = 1.0 - smoothstep(0.025, 0.085, abs(s));
    color = mix(color, vec3(0.75, 0.84, 0.92), zeroBand * 0.35);
    float cLine = contourMask(abs(s) * 1.4 + localY * 0.35, max(4.0, uContours * 0.6), 0.55);
    color = mix(color, color * 0.56, cLine * 0.35);
    color = mix(color, color * 0.66, edge * 0.32);

    // Overlay temporal evolution as a crisp rim/edge aura (growing |w| vs shrinking |w| vs flip)
    if (activeMask > 0.01) {
      float growing = step(abs(valA), abs(valB));
      vec3 auraCol = signFlip > 0.5
        ? vec3(1.0, 0.24, 0.84)
        : mix(vec3(0.20, 0.86, 1.0), vec3(0.32, 1.0, 0.62), growing);
      float auraStrength = clamp(vNormDelta, 0.0, 1.0) * (edge * 0.72 + rim * 0.55 + vFlipProximity * 0.7);
      color = mix(color, auraCol, clamp(auraStrength, 0.0, 0.88));
    }
  } else if (uShadeMode == 2) {
    // ------------------------------------------------------------------------
    // MODE 2: SIGN-CROSSING (Polarity & Sign-Reversal Anatomy)
    // ------------------------------------------------------------------------
    if (activeMask < 0.05) {
      // Quiet / unchanged parameters recede into dark blueprint glass
      vec3 glass = vec3(0.038, 0.058, 0.092) * (0.65 + 0.35 * ndl);
      vec3 wire = vec3(0.12, 0.22, 0.34);
      color = mix(glass, wire, edge * 0.72 + rim * 0.18);
      alpha = 0.24 + edge * 0.26;
    } else if (signFlip > 0.5) {
      // Vivid polarity inversions: + -> - in crimson-magenta, - -> + in electric violet
      bool posToNeg = valA > 0.0;
      vec3 flipBase = posToNeg ? vec3(1.00, 0.16, 0.44) : vec3(0.68, 0.28, 1.00);
      vec3 flipHot = posToNeg ? vec3(1.00, 0.65, 0.78) : vec3(0.88, 0.74, 1.00);
      float pulse = 0.86 + 0.14 * sin(uTime * 4.5 + vMeta.z * 0.05);
      color = mix(flipBase, flipHot, vFlipProximity * 0.75) * (0.72 + 0.45 * ndl + 0.35 * rim) * pulse;
      color = mix(color, vec3(1.0, 0.96, 1.0), edge * 0.42 + vFlipProximity * 0.52);
      alpha = 1.0;
    } else {
      // Same-sign magnitude evolution: growth (saturated) vs decay (muted)
      float mag = clamp(vNormDelta, 0.0, 1.0);
      bool growing = abs(valB) > abs(valA);
      vec3 growCol = valB >= 0.0 ? vec3(0.95, 0.68, 0.18) : vec3(0.10, 0.78, 0.92);
      vec3 decayCol = valA >= 0.0 ? vec3(0.36, 0.29, 0.18) : vec3(0.14, 0.32, 0.38);
      vec3 col = growing ? growCol : decayCol;
      color = col * (0.48 + 0.52 * ndl) * (0.55 + 0.55 * mag);
      color = mix(color, color * 0.62, edge * 0.45);
      alpha = growing ? 0.92 : 0.72;
    }
  } else if (uShadeMode == 3) {
    // ------------------------------------------------------------------------
    // MODE 3: COHERENCE-FIELD (Coherent Collective Waves vs Sparse/Incoherent Spikes)
    // ------------------------------------------------------------------------
    if (activeMask < 0.05) {
      vec3 darkBed = vec3(0.042, 0.058, 0.088) * (0.65 + 0.35 * ndl);
      color = mix(darkBed, vec3(0.12, 0.19, 0.28), edge * 0.65);
      alpha = 0.30 + edge * 0.24;
    } else {
      float mag = clamp(vNormDelta, 0.0, 1.0);
      // Coherent collective regions: jade-turquoise (-Δ) & harmonic gold (+Δ)
      vec3 cohNeg = vec3(0.10, 0.86, 0.68);
      vec3 cohPos = vec3(0.98, 0.82, 0.26);
      vec3 cohCol = delta < 0.0 ? cohNeg : cohPos;

      // Incoherent noise vs sparse needle spikes: coral-crimson -> white-hot crystal
      float spikeFactor = clamp((localConc - 1.35) / 2.6, 0.0, 1.0);
      vec3 noiseCol = vec3(0.58, 0.22, 0.30);
      vec3 spikeCol = vec3(1.00, 0.24, 0.28);
      vec3 incohCol = mix(noiseCol, spikeCol, spikeFactor);

      // Smooth blend controlled strictly by spatial coherence [0..1]
      float cohBlend = smoothstep(0.24, 0.74, coherence);
      vec3 fieldCol = mix(incohCol, cohCol, cohBlend);

      // Traveling harmonic wave across coherent patches so collective patterns visually flow together
      float harmonic = sin((vWorldPos.x * 0.85 - vWorldPos.z * 0.65) - uTime * 2.4 * uDirection) * 0.5 + 0.5;
      float ribbonGlow = cohBlend * smoothstep(0.55, 0.95, harmonic) * 0.26 * mag;

      color = fieldCol * (0.48 + 0.54 * ndl) * (0.52 + 0.62 * mag);
      color += cohCol * ribbonGlow;
      color += vec3(1.0, 0.88, 0.76) * halfSpec * (0.25 + 0.55 * cohBlend + 0.45 * spikeFactor);
      color = mix(color, vec3(1.0, 0.85, 0.75), spikeFactor * (1.0 - cohBlend) * (edge * 0.65 + rim * 0.4));
      color = mix(color, color * 0.64, edge * 0.32 * cohBlend);
      alpha = 0.82 + 0.18 * max(cohBlend, spikeFactor);
    }
  } else {
    // ------------------------------------------------------------------------
    // MODE 4: TENSOR-ENERGY (Cross-Tensor Update Magnitude Comparison)
    // ------------------------------------------------------------------------
    float eTensor = uIsIdentical > 0.5 ? 0.0 : clamp(tensorEnergy, 0.0, 1.0);
    float eLocal = clamp(vNormDelta, 0.0, 1.0);
    float combined = clamp(eTensor * 0.76 + eLocal * 0.28, 0.0, 1.0);

    vec3 baseCol = energyRamp(combined);
    float lit = 0.48 + 0.54 * ndl + 0.18 * rim;
    color = baseCol * lit + vec3(0.95, 0.88, 0.72) * halfSpec * (0.15 + 0.55 * eTensor);

    float cLine = contourMask(eTensor * 2.0 + vHeightField * 0.6 * localY, max(3.0, uContours * 0.5), 0.6);
    color = mix(color, color * 0.58, cLine * 0.35);
    color = mix(color, color * 0.65, edge * 0.34);

    // Subtle warm specular rim on the highest-energy tensors
    color += vec3(1.0, 0.72, 0.25) * rimSpec * eTensor * 0.38;
  }

  // Layer focus dimming
  if (vDimmed > 0.5) {
    color *= 0.24;
    alpha *= 0.48;
  }

  // Hovered & Selected crisp workbench highlights
  if (vHovered > 0.5) {
    color = mix(color, vec3(1.0, 0.88, 0.40), 0.35 + edge * 0.6);
    alpha = 1.0;
  }
  if (vSelected > 0.5) {
    float selPulse = 0.82 + 0.18 * sin(uTime * 5.2);
    color = mix(color, vec3(0.40, 0.98, 1.0), 0.30 + edge * 0.70 * selPulse);
    alpha = 1.0;
  }

  gl_FragColor = vec4(color, alpha);
}
