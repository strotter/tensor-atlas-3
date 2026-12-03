import type { BF16Breakdown, FP32Breakdown } from './types';

// Shared scratch buffers to avoid allocations in tight conversion loops
const scratchBuf = new ArrayBuffer(4);
const scratchF32 = new Float32Array(scratchBuf);
const scratchU32 = new Uint32Array(scratchBuf);

/**
 * Converts IEEE-754 float32 to bfloat16 (16-bit unsigned integer)
 * using round-to-nearest-even semantics.
 */
export function float32ToBf16(val: number): number {
  if (Number.isNaN(val)) {
    return 0x7fc0;
  }
  scratchF32[0] = val;
  const bits = scratchU32[0];
  // Round-to-nearest-even: add 0x7fff + LSB of upper 16 bits
  const lsb = (bits >>> 16) & 1;
  const roundingBias = 0x7fff + lsb;
  const rounded = (bits + roundingBias) >>> 16;
  return rounded & 0xffff;
}

/**
 * Converts a bfloat16 16-bit word back to IEEE-754 float32.
 */
export function bf16ToFloat32(word: number): number {
  scratchU32[0] = (word & 0xffff) << 16;
  return scratchF32[0];
}

/**
 * Quantizes a JS number to exact bf16 precision and returns both word & float.
 */
export function quantizeBf16(val: number): { word: number; floatVal: number } {
  const word = float32ToBf16(val);
  return { word, floatVal: bf16ToFloat32(word) };
}

/**
 * Formats a bfloat16 word as lowercase 4-character hex (e.g. "bd2f", "3c08").
 */
export function bf16ToHex(word: number): string {
  return (word & 0xffff).toString(16).padStart(4, '0');
}

/**
 * Returns full sign / exponent / mantissa breakdown for inspector display.
 */
export function decodeBf16Bits(word: number): BF16Breakdown {
  const w = word & 0xffff;
  const sign = (w >>> 15) & 1;
  const exponent = (w >>> 7) & 0xff;
  const mantissa = w & 0x7f;
  return {
    word: w,
    hex: bf16ToHex(w),
    value: bf16ToFloat32(w),
    sign,
    exponent,
    mantissa,
    exponentBits: exponent.toString(2).padStart(8, '0'),
    mantissaBits: mantissa.toString(2).padStart(7, '0'),
  };
}

/**
 * Formats an IEEE-754 float32 value as lowercase 8-character hex.
 */
export function fp32ToHex(val: number): string {
  scratchF32[0] = val;
  return (scratchU32[0] >>> 0).toString(16).padStart(8, '0');
}

/**
 * Returns full lossless IEEE-754 float32 sign / exponent / mantissa breakdown.
 */
export function decodeFp32Bits(val: number): FP32Breakdown {
  scratchF32[0] = val;
  const w = scratchU32[0] >>> 0;
  const sign = (w >>> 31) & 1;
  const exponent = (w >>> 23) & 0xff;
  const mantissa = w & 0x7fffff;
  return {
    word: w,
    hex: w.toString(16).padStart(8, '0'),
    value: scratchF32[0],
    sign,
    exponent,
    mantissa,
    exponentBits: exponent.toString(2).padStart(8, '0'),
    mantissaBits: mantissa.toString(2).padStart(23, '0'),
  };
}
