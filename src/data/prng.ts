/**
 * Pure deterministic coordinate hashing and distribution transforms.
 * Enables O(1) lazy random access to any tensor coordinate (seed, tensorHash, r, c)
 * without allocating full-model weight matrices or sequential PRNG state.
 */

export function fnv1a32(str: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** SplitMix32 finalizer for high-quality avalanche on integer inputs */
export function mix32(x: number): number {
  let z = (x + 0x9e3779b9) | 0;
  z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
  z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
  return (z ^ (z >>> 16)) >>> 0;
}

/** Deterministic 32-bit hash of (seed, tensorHash, a, b) */
export function hash4(seed: number, tensorHash: number, a: number, b: number): number {
  let h = (seed ^ tensorHash) | 0;
  h = mix32(h ^ Math.imul(a | 0, 0x27d4eb2d));
  h = mix32(h ^ Math.imul(b | 0, 0x165667b1));
  return h >>> 0;
}

/** Uniform float in (0, 1) from a 32-bit unsigned integer */
export function u32ToOpen01(u: number): number {
  return ((u >>> 8) + 0.5) * (1.0 / 16777216.0);
}

/**
 * Fast bounded normal-like variate (mean 0, std ~ 1, strictly within [-2.75, +2.75])
 * using Irwin-Hall sum of 4 independent uniforms derived from 1 hash + 1 mix.
 * Strict soft bound ensures background Gaussian cells never collide with explicit
 * deterministic outlier spike coordinates.
 */
export function boundedNormal(seed: number, tensorHash: number, r: number, c: number): number {
  const h1 = hash4(seed, tensorHash, r, c);
  const h2 = mix32(h1 ^ 0x517cc1b7);
  // Extract four 16-bit uniforms in [0, 1]
  const u1 = (h1 & 0xffff) / 65535;
  const u2 = (h1 >>> 16) / 65535;
  const u3 = (h2 & 0xffff) / 65535;
  const u4 = (h2 >>> 16) / 65535;
  // Sum of 4 U[0,1] has mean 2.0 and variance 4/12 = 1/3 -> std = 0.57735
  // Multiply by sqrt(3) = 1.73205 -> mean 0, std 1.0, range [-3.46, +3.46]
  const z = (u1 + u2 + u3 + u4 - 2.0) * 1.7320508;
  // Softly compress extreme tail so background never exceeds ±2.75σ
  return Math.tanh(z * 0.42) * 2.75;
}

/** Deterministic sign (-1 or +1) from hash */
export function hashSign(u: number): number {
  return (u & 1) === 0 ? 1 : -1;
}
