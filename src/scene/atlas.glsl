// ============================================================================
// WEIGHT ATLAS // atlas.glsl
// GPU-interpolated instanced morphing + 4 analytical tensor shader modes:
//   0: hypso         - Hypsometric elevation ramp + anti-aliased contours
//   1: bf16-lattice  - Faceted metallic mosaic (variance & coherence shimmer)
//   2: outlier-xray  - Anomaly isolation (dimmed Gaussian glass + neon spikes)
//   3: sign-polarity - Diverging cyan (-) vs amber (+) with zero-crossing seams
// ============================================================================

#pragma vertex
precision highp float;

attribute vec3 aFromPos;
attribute vec4 aFromRot;
attribute vec3 aFromScale;

attribute vec3 aToPos;
attribute vec4 aToRot;
attribute vec3 aToScale;

// x: signedPeak, y: maxAbs, z: rmsRatio, w: variance
attribute vec4 aMetrics;
// x: kurtosis, y: sparsity, z: isOutlier (0/1), w: coherence
attribute vec4 aExtra;
// x: layerNorm [0..1], y: groupId (0=emb,1=ln,2=attn,3=mlp), z: globalIndex, w: elevation
attribute vec4 aMeta;

uniform float uMorph;
uniform float uTime;
uniform float uSelectedId;
uniform float uHoveredId;
uniform float uFocusedLayer; // -99.0 when unfocused, else layerIndex (-1..28)
uniform float uCurtainShimmer;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec3 vLocalPos;
varying vec2 vUv;
varying vec4 vMetrics;
varying vec4 vExtra;
varying vec4 vMeta;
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
  // Stagger morph smoothly across layers L00..L27
  float delay = aMeta.x * 0.22;
  float span = 0.78;
  float t = smoothstep(delay, delay + span, clamp(uMorph, 0.0, 1.0));

  vec3 pos = mix(aFromPos, aToPos, t);
  vec4 rot = quatNlerp(aFromRot, aToRot, t);
  vec3 scl = mix(aFromScale, aToScale, t);

  // Subtle parabolic breathing arc during mid-morph
  float arc = sin(t * 3.14159265) * (0.65 + aExtra.z * 1.1);
  pos.y += arc;

  // Subtle ribbon sway when viewing hanging curtains
  if (uCurtainShimmer > 0.5) {
    float wave = sin(uTime * 1.35 + pos.y * 0.45 + pos.x * 0.25) * 0.08 * aExtra.w;
    pos.z += wave;
  }

  float isSel = 1.0 - step(0.5, abs(aMeta.z - uSelectedId));
  float isHov = 1.0 - step(0.5, abs(aMeta.z - uHoveredId));

  // Pop selected/hovered tile slightly for crisp tactile feedback
  float pop = 1.0 + isSel * 0.22 + isHov * 0.14;
  scl *= vec3(pop, 1.0 + isSel * 0.18 + isHov * 0.1, pop);

  vec3 scaled = position * scl;
  vec3 rotated = applyQuat(rot, scaled);
  vec3 worldPosition = pos + rotated;
  vec3 worldNormal = normalize(applyQuat(rot, normal));

  // Layer focus dimming (only active when zoomed into a specific layer)
  float layerIdx = floor(aMeta.x * 29.0 - 1.0 + 0.5);
  float focused = step(-2.0, uFocusedLayer);
  float matchesLayer = 1.0 - step(0.5, abs(layerIdx - uFocusedLayer));
  vDimmed = focused * (1.0 - matchesLayer);

  vWorldPos = worldPosition;
  vWorldNormal = worldNormal;
  vLocalPos = position;
  vUv = uv;
  vMetrics = aMetrics;
  vExtra = aExtra;
  vMeta = aMeta;
  vSelected = isSel;
  vHovered = isHov;

  gl_Position = projectionMatrix * viewMatrix * vec4(worldPosition, 1.0);
}

#pragma fragment
precision highp float;

uniform float uTime;
uniform int uShadeMode;
uniform float uContours;
uniform float uCurtainShimmer;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec3 vLocalPos;
varying vec2 vUv;
varying vec4 vMetrics;
varying vec4 vExtra;
varying vec4 vMeta;
varying float vSelected;
varying float vHovered;
varying float vDimmed;

// 6-stop hypsometric topographic elevation palette
vec3 hypsoRamp(float t) {
  float x = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.031, 0.098, 0.204); // deep abyssal navy
  vec3 c1 = vec3(0.055, 0.345, 0.455); // marine teal
  vec3 c2 = vec3(0.129, 0.612, 0.431); // alpine emerald
  vec3 c3 = vec3(0.898, 0.714, 0.282); // warm ridge gold
  vec3 c4 = vec3(0.945, 0.369, 0.153); // volcanic ember
  vec3 c5 = vec3(1.000, 0.125, 0.245); // incandescent outlier red

  if (x < 0.22) return mix(c0, c1, x / 0.22);
  if (x < 0.44) return mix(c1, c2, (x - 0.22) / 0.22);
  if (x < 0.66) return mix(c2, c3, (x - 0.44) / 0.22);
  if (x < 0.85) return mix(c3, c4, (x - 0.66) / 0.19);
  return mix(c4, c5, (x - 0.85) / 0.15);
}

// Anti-aliased procedural contour line mask using screen-space derivatives
float contourMask(float fieldVal, float density, float thickness) {
  if (density < 0.5) return 0.0;
  float scaled = fieldVal * density;
  float dist = abs(fract(scaled - 0.5) - 0.5);
  float fw = max(fwidth(scaled), 0.0008);
  return 1.0 - smoothstep(thickness * fw, (thickness + 1.1) * fw, dist);
}

// Crisp per-tile face border wireframe mask
float tileEdgeMask(vec2 uv, float widthPx) {
  vec2 d = min(uv, 1.0 - uv);
  vec2 fw = max(fwidth(uv), vec2(0.0015));
  vec2 edge = 1.0 - smoothstep(fw * widthPx, fw * (widthPx + 1.25), d);
  return max(edge.x, edge.y);
}

void main() {
  vec3 V = normalize(cameraPosition - vWorldPos);
  // Crisp faceted normal blends geometric normal with flat face derivative
  vec3 geomN = normalize(vWorldNormal);
  vec3 dCross = cross(dFdx(vWorldPos), dFdy(vWorldPos));
  vec3 flatN = length(dCross) > 1e-6 ? normalize(dCross) : geomN;
  vec3 N = normalize(mix(geomN, flatN, 0.55));
  if (!gl_FrontFacing) N = -N;

  vec3 keyDir = normalize(vec3(0.52, 0.78, 0.35));
  vec3 rimDir = normalize(vec3(-0.65, 0.35, -0.68));
  float ndl = max(dot(N, keyDir), 0.0);
  float rim = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 2.6);
  float halfSpec = pow(max(dot(N, normalize(keyDir + V)), 0.0), 28.0);
  float rimSpec = pow(max(dot(N, normalize(rimDir + V)), 0.0), 18.0);

  float signedPeak = vMetrics.x;
  float maxAbs = vMetrics.y;
  float rmsRatio = vMetrics.z;
  float variance = vMetrics.w;
  float isOutlier = vExtra.z;
  float coherence = vExtra.w;
  float groupId = vMeta.y;
  float elev = vMeta.w;

  float edge = tileEdgeMask(vUv, 0.85);
  vec3 color = vec3(0.0);
  float alpha = 1.0;

  // Height field value rises along each tile's vertical profile for true 3D contours
  float localHeight = clamp(vLocalPos.y + 0.5, 0.0, 1.0);
  float topoField = elev * (0.28 + 0.72 * localHeight);

  if (uShadeMode == 0) {
    // ------------------------------------------------------------------------
    // MODE 0: HYPSOMETRIC ELEVATION + CONTOURS
    // ------------------------------------------------------------------------
    float normElev = clamp(topoField * 0.44 + isOutlier * 0.22, 0.0, 1.0);
    vec3 baseCol = hypsoRamp(normElev);

    // Subtle lighting to define relief slabs without washing out elevation hue
    float lit = 0.52 + 0.52 * ndl + 0.16 * rim;
    color = baseCol * lit + vec3(0.18, 0.22, 0.28) * halfSpec * 0.35;

    // Anti-aliased topographic contour lines + bold major index lines
    float minorC = contourMask(topoField, uContours, 0.65);
    float majorC = uContours < 0.5 ? 0.0 : contourMask(topoField, max(1.0, uContours * 0.2), 1.05);
    vec3 contourCol = mix(vec3(0.04, 0.07, 0.11), vec3(1.0, 0.92, 0.72), smoothstep(0.62, 0.95, normElev));
    color = mix(color, contourCol, minorC * 0.48);
    color = mix(color, vec3(0.96, 0.98, 1.0), majorC * 0.28);

    // Subtle crisp tile bevel grid
    color = mix(color, color * 0.62, edge * 0.38);

    // Subtle emissive pulse on extreme outlier peaks
    if (isOutlier > 0.5) {
      float pulse = 0.85 + 0.15 * sin(uTime * 3.2 + vMeta.z * 0.07);
      color += vec3(0.45, 0.06, 0.08) * pulse * (0.45 + 0.55 * localHeight);
    }
  } else if (uShadeMode == 1) {
    // ------------------------------------------------------------------------
    // MODE 1: BF16-LATTICE (FACETED METALLIC MOSAIC)
    // ------------------------------------------------------------------------
    float magNorm = clamp(log(1.0 + max(0.0, maxAbs) * 7.5) * 0.38, 0.0, 1.0);
    float varNorm = clamp(sqrt(max(0.0, variance)) * 14.0, 0.0, 1.0);

    vec3 darkAlloy = vec3(0.085, 0.115, 0.165);
    vec3 brushedSteel = vec3(0.24, 0.38, 0.49);
    vec3 gildedGold = vec3(0.92, 0.69, 0.29);
    vec3 hotCore = vec3(1.0, 0.22, 0.30);

    vec3 metalBase = mix(darkAlloy, brushedSteel, clamp(coherence * 0.85 + varNorm * 0.35, 0.0, 1.0));
    metalBase = mix(metalBase, gildedGold, smoothstep(0.32, 0.78, magNorm));
    metalBase = mix(metalBase, hotCore, isOutlier * 0.85);

    // Anisotropic shimmer across coherent ribbons (especially dramatic in curtain mode)
    float shimmerPhase = sin(vWorldPos.y * 1.4 + vWorldPos.x * 0.65 - uTime * 1.8) * 0.5 + 0.5;
    float shimmer = (0.25 + 0.75 * shimmerPhase) * coherence * (0.45 + uCurtainShimmer * 0.65);

    vec3 keyCol = vec3(0.82, 0.94, 1.0);
    vec3 rimCol = vec3(1.0, 0.68, 0.34);
    color = metalBase * (0.34 + 0.72 * ndl);
    color += keyCol * halfSpec * (0.55 + magNorm * 0.75);
    color += rimCol * (rim * 0.45 + rimSpec * 0.55) * (0.4 + shimmer * 0.7);

    // Metallic facet seams
    color = mix(color, vec3(0.03, 0.045, 0.07), edge * 0.55);
    if (isOutlier > 0.5) {
      color += vec3(0.55, 0.14, 0.12) * (0.65 + 0.35 * shimmerPhase);
    }
  } else if (uShadeMode == 2) {
    // ------------------------------------------------------------------------
    // MODE 2: OUTLIER-XRAY (ANOMALY ISOLATION)
    // ------------------------------------------------------------------------
    if (isOutlier < 0.5) {
      // Dim normal Gaussian weights into translucent dark blueprint wireframe
      vec3 glassCol = vec3(0.042, 0.068, 0.108) * (0.65 + 0.35 * ndl);
      vec3 wireCol = vec3(0.14, 0.28, 0.40) * (0.45 + 0.55 * clamp(rmsRatio - 0.7, 0.0, 1.0));
      color = mix(glassCol, wireCol, edge * 0.82 + rim * 0.22);
      alpha = 0.28 + edge * 0.32;
    } else {
      // Illuminate heavy-tailed outlier clusters & LayerNorm spikes in neon crimson/amber
      float pulse = 0.86 + 0.14 * sin(uTime * 4.2 + vMeta.z * 0.11);
      float isLN = 1.0 - step(0.5, abs(groupId - 1.0));
      vec3 spikeCol = mix(vec3(1.0, 0.12, 0.28), vec3(1.0, 0.72, 0.12), isLN * 0.75 + clamp(log(1.0 + maxAbs) * 0.18, 0.0, 0.55));
      color = spikeCol * (0.85 + 0.45 * ndl + 0.35 * rim) * pulse;
      color = mix(color, vec3(1.0, 0.96, 0.88), edge * 0.45 + halfSpec * 0.4);
      alpha = 1.0;
    }
  } else {
    // ------------------------------------------------------------------------
    // MODE 3: SIGN-POLARITY (DIVERGING BIPOLAR MAP)
    // ------------------------------------------------------------------------
    // Map signedPeak into [-1, +1] with log compression so both normal and spike polarities stay rich
    float s = sign(signedPeak) * clamp(log(1.0 + abs(signedPeak) * 14.0) * 0.44, 0.0, 1.0);
    vec3 negDeep = vec3(0.03, 0.24, 0.36);
    vec3 negBright = vec3(0.06, 0.84, 1.00);
    vec3 zeroSlate = vec3(0.09, 0.11, 0.15);
    vec3 posDeep = vec3(0.42, 0.16, 0.05);
    vec3 posBright = vec3(1.00, 0.58, 0.12);

    vec3 polarCol;
    if (s < 0.0) {
      float a = -s;
      polarCol = a < 0.45 ? mix(zeroSlate, negDeep, a / 0.45) : mix(negDeep, negBright, (a - 0.45) / 0.55);
    } else {
      float a = s;
      polarCol = a < 0.45 ? mix(zeroSlate, posDeep, a / 0.45) : mix(posDeep, posBright, (a - 0.45) / 0.55);
    }

    color = polarCol * (0.54 + 0.52 * ndl) + vec3(0.15) * halfSpec * 0.35;

    // Crisp zero-crossing seam + polarity contours
    float zeroBand = 1.0 - smoothstep(0.03, 0.095, abs(s));
    color = mix(color, vec3(0.92, 0.96, 1.0), zeroBand * 0.78);
    float cLine = uContours < 0.5 ? 0.0 : contourMask(abs(s) * 1.4, max(4.0, uContours * 0.7), 0.55);
    color = mix(color, color * 0.55, cLine * 0.38);
    color = mix(color, color * 0.68, edge * 0.32);

    if (isOutlier > 0.5) {
      color += polarCol * 0.35;
    }
  }

  // Layer focus dimming (when zoomed into a layer)
  if (vDimmed > 0.5) {
    color *= 0.28;
    alpha *= 0.55;
  }

  // Hovered & Selected crisp terminal highlights
  if (vHovered > 0.5) {
    color = mix(color, vec3(1.0, 0.85, 0.38), 0.32 + edge * 0.58);
    alpha = 1.0;
  }
  if (vSelected > 0.5) {
    float selPulse = 0.82 + 0.18 * sin(uTime * 5.0);
    color = mix(color, vec3(0.42, 0.97, 1.0), 0.28 + edge * 0.72 * selPulse);
    alpha = 1.0;
  }

  gl_FragColor = vec4(color, alpha);
}
