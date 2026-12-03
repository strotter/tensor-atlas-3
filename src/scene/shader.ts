import atlasSource from './atlas.glsl?raw';

export type ShadeMode =
  | 'delta-flow'
  | 'state-echo'
  | 'sign-crossing'
  | 'coherence-field'
  | 'tensor-energy';

export type DeformMode = 'relief' | 'bipolar-delta' | 'state-height';

export const SHADE_MODE_INDEX: Record<ShadeMode, number> = {
  'delta-flow': 0,
  'state-echo': 1,
  'sign-crossing': 2,
  'coherence-field': 3,
  'tensor-energy': 4,
};

export const DEFORM_MODE_INDEX: Record<DeformMode, number> = {
  relief: 0,
  'bipolar-delta': 1,
  'state-height': 2,
};

export const SHADE_MODE_META: Record<
  ShadeMode,
  { label: string; shortKey: string; legendTicks: string; description: string }
> = {
  'delta-flow': {
    label: 'delta-flow',
    shortKey: 'd',
    legendTicks: '−Δ cyan | calm | +Δ amber · ⇄ magenta flip',
    description: 'Signed change B−A with directional flow & zero-crossing beacons',
  },
  'state-echo': {
    label: 'state-echo',
    shortKey: 'e',
    legendTicks: '−w(t) teal | 0 | +w(t) gold · rim=|Δ|',
    description: 'Interpolated parameter value w(t) with temporal rim aura',
  },
  'sign-crossing': {
    label: 'sign-crossing',
    shortKey: 's',
    legendTicks: 'same-sign grow/decay · +→− crimson · −→+ violet',
    description: 'Isolates polarity reversals & growth/decay against quiet X-ray glass',
  },
  'coherence-field': {
    label: 'coherence-field',
    shortKey: 'c',
    legendTicks: 'sparse spike coral · coherent wave jade/gold',
    description: 'Separates spatially coherent collective change from isolated/incoherent updates',
  },
  'tensor-energy': {
    label: 'tensor-energy',
    shortKey: 't',
    legendTicks: 'quiet indigo → violet → tangerine → peak gold',
    description: 'Highlights cross-tensor update magnitude differences & relative change budget',
  },
};

export const ATLAS_GLSL_SOURCE: string = atlasSource;

export function parseAtlasShaders(): { vertexShader: string; fragmentShader: string } {
  const vertMarker = '#pragma vertex';
  const fragMarker = '#pragma fragment';
  const vStart = atlasSource.indexOf(vertMarker);
  const fStart = atlasSource.indexOf(fragMarker);
  if (vStart === -1 || fStart === -1 || fStart <= vStart) {
    throw new Error('Invalid atlas.glsl markers');
  }
  const vertexShader = atlasSource.slice(vStart + vertMarker.length, fStart).trim();
  const fragmentShader = atlasSource.slice(fStart + fragMarker.length).trim();
  return { vertexShader, fragmentShader };
}
