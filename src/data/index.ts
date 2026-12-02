export * from './types';
export * from './bf16';
export * from './prng';
export { SyntheticCheckpointProvider } from './syntheticProvider';

import { SyntheticCheckpointProvider } from './syntheticProvider';
import type { TensorCheckpointProvider } from './types';

let defaultProvider: TensorCheckpointProvider | null = null;

export function getDefaultCheckpointProvider(): TensorCheckpointProvider {
  if (!defaultProvider) {
    defaultProvider = new SyntheticCheckpointProvider({ tileSize: 128 });
  }
  return defaultProvider;
}
