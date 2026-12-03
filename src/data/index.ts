export * from './types';
export * from './bf16';
export * from './prng';
export { SyntheticCheckpointProvider } from './syntheticProvider';
export {
  ARITHMETIC_MODEL_CONFIG,
  MaterializedCheckpointProvider,
  TWO_BLOCK_CATALOG,
} from './materializedProvider';
export { analyzeTemporalPair } from './temporalAnalysis';
export {
  fetchRecordedMetadata,
  loadRecordedTemporalPair,
  nearestRecordedStep,
  type RecordedCheckpointMetadata,
  type RecordedTemporalPair,
  type RecordedTrainingLoss,
} from './recordedCheckpoints';
export {
  buildSyntheticExperimentPair,
  getExperimentSpec,
  SYNTHETIC_EXPERIMENTS,
  syntheticLossAtStep,
  TRAINING_PHASE_PRESETS,
  type TrainingPhasePreset,
} from './syntheticExperiments';

import { buildSyntheticExperimentPair } from './syntheticExperiments';
import type { ExperimentId, TemporalCheckpointPair, TensorCheckpointProvider } from './types';

const pairCache = new Map<string, TemporalCheckpointPair>();

export function getTemporalExperimentPair(
  experimentId: ExperimentId,
  stepA?: number,
  stepB?: number
): TemporalCheckpointPair {
  const key =
    experimentId === 'training-sequence'
      ? `${experimentId}:${stepA ?? 'd'}:${stepB ?? 'd'}`
      : experimentId;
  let cached = pairCache.get(key);
  if (!cached) {
    cached = buildSyntheticExperimentPair(experimentId, { stepA, stepB });
    // Keep cache bounded so scrubbing arbitrary pairs across 301 steps never leaks memory
    if (pairCache.size > 24) {
      const oldest = pairCache.keys().next().value;
      if (oldest) pairCache.delete(oldest);
    }
    pairCache.set(key, cached);
  }
  return cached;
}

export function getDefaultCheckpointProvider(): TensorCheckpointProvider {
  return getTemporalExperimentPair('training-sequence').providerB;
}
