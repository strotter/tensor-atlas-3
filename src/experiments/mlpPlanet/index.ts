export {
  computeMlpSnapshot,
  type MlpChannelNode,
  type MlpComputationSnapshot,
  type MlpHiddenNeuron,
  type MlpProbeSelection,
  type MlpSynapseEdge,
  type SignalBasis,
  type UniverseBodyData,
} from './mlpComputation';
export {
  ALTITUDE_STOPS,
  computeNodeLayoutPositions,
  DEFAULT_PLANETARY_CONFIG,
  distanceToApproach,
  evaluateTransitionState,
  PLANETARY_THEMES,
  PLANETARY_VISUAL_PRESETS,
  type AltitudeStop,
  type AltitudeStopId,
  type FilamentStyle,
  type MlpNodeSpatialLayout,
  type NeuronArrangement,
  type PlanetaryShaderTheme,
  type PlanetaryThemePalette,
  type PlanetaryVisualConfig,
  type PlanetaryVisualPreset,
  type SpatialTopology,
  type TransitionBlendState,
  type TransitionCurve,
} from './visualConfig';
export { PLANETARY_GLSL_SOURCE } from './planetaryShaders';
export {
  MlpPlanetScene,
  type FocusedEntity,
  type MlpPlanetSceneProps,
  type PlanetaryTelemetry,
} from './MlpPlanetScene';
export { MlpPlanetControls, type MlpPlanetControlsProps } from './MlpPlanetControls';
