import { analyzeTemporalPair } from './temporalAnalysis';
import { MaterializedCheckpointProvider, TWO_BLOCK_CATALOG } from './materializedProvider';
import type { HealthCheckReport, TemporalCheckpointPair } from './types';

export interface RecordedTensorCatalogEntry {
  name: string;
  axes: string[];
  shape: number[];
  dtype: string;
  tied_to?: string | null;
}

export interface RecordedTrainingLoss {
  steps: number[];
  values: number[];
}

export interface RecordedCheckpointMetadata {
  parameter_steps: number[];
  catalog: { parameters: RecordedTensorCatalogEntry[] };
  training_loss: RecordedTrainingLoss;
  manifest?: Record<string, unknown>;
  config?: Record<string, unknown>;
  summary?: Record<string, unknown>;
}

export interface RecordedTemporalPair {
  pair: TemporalCheckpointPair;
  providerHealthA: HealthCheckReport;
  providerHealthB: HealthCheckReport;
}

const RECENT_STEP_CACHE_SIZE = 4;
const recentSteps = new Map<string, MaterializedCheckpointProvider>();

function expectedSourceAxes(name: string): string[] {
  if (name === 'token.weight') return ['token_id', 'residual_feature'];
  if (name === 'position.weight') return ['position', 'residual_feature'];
  if (name === 'output.weight') return ['vocabulary', 'residual_feature'];
  if (name.endsWith('.mlp.0.weight')) return ['mlp_feature', 'residual_feature'];
  if (name.endsWith('.mlp.0.bias')) return ['mlp_feature'];
  if (name.endsWith('.mlp.2.weight')) return ['residual_feature', 'mlp_feature'];
  if (name.endsWith('.mlp.2.bias')) return ['residual_feature'];
  if (name.endsWith('.attn.o.weight')) {
    return ['residual_feature', 'attention_projection_feature'];
  }
  if (name.endsWith('.attn.o.bias')) return ['residual_feature'];
  if (/\.attn\.[qkv]\.weight$/.test(name)) {
    return ['attention_projection_feature', 'residual_feature'];
  }
  if (/\.attn\.[qkv]\.bias$/.test(name)) return ['attention_projection_feature'];
  if (name.includes('norm') || name.includes('.ln1.') || name.includes('.ln2.')) {
    return ['residual_feature'];
  }
  throw new Error(`No recorded source-axis mapping is defined for ${name}`);
}

function expectedSourceShape(shape: readonly [number, number]): number[] {
  return shape[0] === 1 ? [shape[1]] : [...shape];
}

function sameNumbers(actual: readonly number[], expected: readonly number[]): boolean {
  return actual.length === expected.length && actual.every((value, index) => value === expected[index]);
}

function sameStrings(actual: readonly string[], expected: readonly string[]): boolean {
  return actual.length === expected.length && actual.every((value, index) => value === expected[index]);
}

function parseJsonObject(value: string, description: string): Record<string, unknown> {
  try {
    const parsed: unknown = JSON.parse(value);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('expected a JSON object');
    }
    return parsed as Record<string, unknown>;
  } catch (error) {
    throw new Error(`Invalid ${description}: ${error instanceof Error ? error.message : String(error)}`);
  }
}

function validateMetadata(value: unknown): RecordedCheckpointMetadata {
  if (!value || typeof value !== 'object') throw new Error('The recorded metadata response is not an object');
  const metadata = value as Partial<RecordedCheckpointMetadata>;
  if (!Array.isArray(metadata.parameter_steps) || metadata.parameter_steps.length === 0) {
    throw new Error('Recorded metadata has no parameter_steps');
  }
  const steps = metadata.parameter_steps;
  if (
    steps.some((step) => !Number.isInteger(step) || step < 0) ||
    steps.some((step, index) => index > 0 && step <= steps[index - 1])
  ) {
    throw new Error('parameter_steps must contain increasing non-negative integers');
  }

  const parameters = metadata.catalog?.parameters;
  if (!Array.isArray(parameters) || parameters.length !== TWO_BLOCK_CATALOG.length) {
    throw new Error(
      `Recorded parameter catalog must contain ${TWO_BLOCK_CATALOG.length} entries; got ${parameters?.length ?? 0}`
    );
  }

  for (let index = 0; index < TWO_BLOCK_CATALOG.length; index++) {
    const expected = TWO_BLOCK_CATALOG[index];
    const actual = parameters[index];
    const shape = expectedSourceShape(expected.shape);
    const axes = expectedSourceAxes(expected.id);
    if (
      actual?.name !== expected.id ||
      actual.dtype !== 'float32' ||
      !Array.isArray(actual.shape) ||
      !sameNumbers(actual.shape, shape) ||
      !Array.isArray(actual.axes) ||
      !sameStrings(actual.axes, axes) ||
      (expected.tiedTo ? actual.tied_to !== expected.tiedTo : actual.tied_to != null)
    ) {
      throw new Error(
        `Recorded catalog mismatch at index ${index} (${expected.id}): expected ${JSON.stringify({ name: expected.id, shape, axes, dtype: 'float32', tied_to: expected.tiedTo ?? null })}, got ${JSON.stringify(actual)}`
      );
    }
  }

  const loss = metadata.training_loss;
  if (
    !loss ||
    !Array.isArray(loss.steps) ||
    !Array.isArray(loss.values) ||
    loss.steps.length !== loss.values.length ||
    loss.steps.some((step, index) => !Number.isInteger(step) || (index > 0 && step <= loss.steps[index - 1])) ||
    loss.values.some((entry) => !Number.isFinite(entry))
  ) {
    throw new Error('Recorded training_loss must contain equally sized, increasing steps and finite values');
  }

  return metadata as RecordedCheckpointMetadata;
}

export async function fetchRecordedMetadata(signal?: AbortSignal): Promise<RecordedCheckpointMetadata> {
  const response = await fetch('/api/meta', { signal, cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`Recorded metadata request failed (${response.status}): ${await response.text()}`);
  }
  return validateMetadata(await response.json());
}

function cacheIdentity(metadata: RecordedCheckpointMetadata): string {
  return JSON.stringify([metadata.config ?? {}, metadata.summary ?? {}, metadata.parameter_steps]);
}

function getCachedStep(identity: string, step: number): MaterializedCheckpointProvider | undefined {
  const key = `${identity}:${step}`;
  const provider = recentSteps.get(key);
  if (!provider) return undefined;
  recentSteps.delete(key);
  recentSteps.set(key, provider);
  return provider;
}

function cacheStep(identity: string, step: number, provider: MaterializedCheckpointProvider): void {
  const key = `${identity}:${step}`;
  recentSteps.delete(key);
  recentSteps.set(key, provider);
  while (recentSteps.size > RECENT_STEP_CACHE_SIZE) {
    const oldest = recentSteps.keys().next().value;
    if (oldest === undefined) break;
    recentSteps.delete(oldest);
  }
}

async function fetchParameter(
  entry: RecordedTensorCatalogEntry,
  step: number,
  signal: AbortSignal
): Promise<Float32Array> {
  const params = new URLSearchParams({ kind: 'parameter', name: entry.name, step: String(step) });
  const response = await fetch(`/api/tensor?${params.toString()}`, { signal, cache: 'no-store' });
  if (!response.ok) {
    const body = await response.text();
    let detail = body ? `: ${body}` : '';
    try {
      const error = JSON.parse(body) as { error?: string };
      detail = error.error ? `: ${error.error}` : '';
    } catch { /* Keep the plain response body as the error detail. */ }
    throw new Error(`Tensor request for ${entry.name} at step ${step} failed (${response.status})${detail}`);
  }

  const header = response.headers.get('X-Tensor-Meta');
  if (!header) throw new Error(`Tensor response for ${entry.name} is missing X-Tensor-Meta`);
  const responseMeta = parseJsonObject(header, `X-Tensor-Meta for ${entry.name}`);
  const expectedShape = expectedSourceShape(TWO_BLOCK_CATALOG.find((item) => item.id === entry.name)!.shape);
  const expectedAxes = expectedSourceAxes(entry.name);
  if (
    responseMeta.kind !== 'parameter' ||
    responseMeta.name !== entry.name ||
    responseMeta.step !== step ||
    responseMeta.dtype !== 'float32' ||
    !Array.isArray(responseMeta.shape) ||
    !sameNumbers(responseMeta.shape as number[], expectedShape) ||
    !Array.isArray(responseMeta.axes) ||
    !sameStrings(responseMeta.axes as string[], expectedAxes)
  ) {
    throw new Error(
      `Tensor metadata mismatch for ${entry.name} at step ${step}: ${JSON.stringify(responseMeta)}`
    );
  }

  const buffer = await response.arrayBuffer();
  const expectedBytes = expectedShape.reduce((product, dimension) => product * dimension, 1) * 4;
  if (buffer.byteLength !== expectedBytes || buffer.byteLength % 4 !== 0) {
    throw new Error(
      `Tensor byte length mismatch for ${entry.name} at step ${step}: expected ${expectedBytes}, got ${buffer.byteLength}`
    );
  }

  const floats = new Float32Array(buffer.byteLength / 4);
  const view = new DataView(buffer);
  for (let index = 0; index < floats.length; index++) {
    const value = view.getFloat32(index * 4, true);
    if (!Number.isFinite(value)) {
      throw new Error(`Tensor ${entry.name} at step ${step} contains a non-finite float32 at index ${index}`);
    }
    floats[index] = value;
  }
  return floats;
}

async function loadRecordedStep(
  metadata: RecordedCheckpointMetadata,
  step: number,
  signal: AbortSignal
): Promise<MaterializedCheckpointProvider> {
  if (!metadata.parameter_steps.includes(step)) {
    throw new Error(`Step ${step} is not present in parameter_steps`);
  }
  const identity = cacheIdentity(metadata);
  const cached = getCachedStep(identity, step);
  if (cached) return cached;

  const tensorMap = new Map<string, Float32Array>();
  const untiedEntries = metadata.catalog.parameters.filter((entry) => !entry.tied_to);
  const tensors = await Promise.all(
    untiedEntries.map(async (entry) => [entry.name, await fetchParameter(entry, step, signal)] as const)
  );
  if (signal.aborted) throw new DOMException('The recorded checkpoint request was aborted', 'AbortError');
  for (const [name, values] of tensors) tensorMap.set(name, values);

  // MaterializedCheckpointProvider aliases tied output.weight to token.weight when omitted.
  const provider = new MaterializedCheckpointProvider(tensorMap, {
    step,
    label: `recorded step ${step}`,
    seed: Number(metadata.config?.seed ?? 1),
  });
  const health = provider.runHealthCheck();
  if (!health.allOk) {
    throw new Error(
      `Recorded provider health check failed at step ${step}: ${health.items.filter((item) => item.status !== 'OK').map((item) => `${item.label}: ${item.detail}`).join('; ')}`
    );
  }
  cacheStep(identity, step, provider);
  return provider;
}

export async function loadRecordedTemporalPair(
  metadata: RecordedCheckpointMetadata,
  stepA: number,
  stepB: number,
  signal: AbortSignal
): Promise<RecordedTemporalPair> {
  let providerA: MaterializedCheckpointProvider;
  let providerB: MaterializedCheckpointProvider;
  if (stepA === stepB) {
    providerA = await loadRecordedStep(metadata, stepA, signal);
    providerB = providerA;
  } else {
    [providerA, providerB] = await Promise.all([
      loadRecordedStep(metadata, stepA, signal),
      loadRecordedStep(metadata, stepB, signal),
    ]);
  }

  const providerHealthA = providerA.runHealthCheck();
  const providerHealthB = providerB.runHealthCheck();
  if (!providerHealthA.allOk || !providerHealthB.allOk) {
    throw new Error('Both recorded checkpoints must pass provider health checks before pairing');
  }

  const pair = analyzeTemporalPair(providerA, providerB, {
    experimentId: 'training-sequence',
    experimentName: 'Recorded arithmetic-motif checkpoints',
    stepA,
    stepB,
    labelA: `step ${stepA}`,
    labelB: `step ${stepB}`,
    expectedSignature: 'Measured parameter evolution from recorded training checkpoints',
  });
  return { pair, providerHealthA, providerHealthB };
}

export function nearestRecordedStep(requested: number, steps: readonly number[]): number {
  if (steps.length === 0) throw new Error('Cannot choose an endpoint without parameter_steps');
  let nearest = steps[0];
  let distance = Math.abs(nearest - requested);
  for (let index = 1; index < steps.length; index++) {
    const candidateDistance = Math.abs(steps[index] - requested);
    if (candidateDistance < distance) {
      nearest = steps[index];
      distance = candidateDistance;
    }
  }
  return nearest;
}
