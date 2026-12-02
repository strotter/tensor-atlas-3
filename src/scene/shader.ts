import atlasSource from './atlas.glsl?raw';

export type ShadeMode = 'hypso' | 'bf16-lattice' | 'outlier-xray' | 'sign-polarity';

export const SHADE_MODE_INDEX: Record<ShadeMode, number> = {
  hypso: 0,
  'bf16-lattice': 1,
  'outlier-xray': 2,
  'sign-polarity': 3,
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
