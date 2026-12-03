import type { ExperimentId } from '../data';
import type { DeformMode, LayoutMode, ShadeMode } from '../scene';

export type BufferTab = 'model' | 'shader' | 'outliers';

export type RepresentationMode = 'atlas' | 'mlp-planet';

export type PlaybackMode = 'paused' | 'forward' | 'reverse' | 'pingpong';

export type ParsedCommand =
  | { type: 'representation'; mode: RepresentationMode; blockIndex?: number; altitude?: 'universe' | 'orbit' | 'mantle' | 'core' }
  | { type: 'layout'; mode: LayoutMode }
  | { type: 'shade'; mode: ShadeMode }
  | { type: 'deform'; mode: DeformMode }
  | { type: 'experiment'; id: ExperimentId }
  | { type: 'alpha'; value: number }
  | { type: 'play'; mode: PlaybackMode }
  | { type: 'steps'; stepA: number; stepB: number }
  | { type: 'vectors'; value: 'on' | 'off' | 'toggle' }
  | { type: 'contours'; count: number }
  | { type: 'zoom_layer'; layer: number }
  | { type: 'zoom_reset' }
  | { type: 'select_tensor'; query: string }
  | { type: 'pins'; value: 'on' | 'off' | 'toggle' }
  | { type: 'glimmer'; value: 'on' | 'off' | 'toggle' }
  | { type: 'drawer'; value: 'open' | 'close' | 'toggle' }
  | { type: 'buf'; tab: BufferTab }
  | { type: 'help' }
  | { type: 'error'; message: string };

export const COMMAND_SUGGESTIONS = [
  'exp training-sequence',
  'exp uniform-shift',
  'exp localized-patch',
  'exp sign-reversals',
  'exp sparse-spikes',
  'exp distributed-drift',
  'exp coherent-patterns',
  'exp identical-null',
  'shade delta-flow',
  'shade state-echo',
  'shade sign-crossing',
  'shade coherence-field',
  'shade tensor-energy',
  'deform relief',
  'deform bipolar-delta',
  'deform state-height',
  'alpha 0',
  'alpha 0.5',
  'alpha 1',
  'play forward',
  'play reverse',
  'play pingpong',
  'play stop',
  'step 400 1600',
  'step 0 3000',
  'layout wall',
  'layout spine',
  'layout curtain',
  'layout torus',
  'layout scatter',
  'planet',
  'planet B0',
  'planet B1',
  'planet universe',
  'planet orbit',
  'planet mantle',
  'planet core',
  'atlas',
  'zoom layer 0',
  'zoom layer 1',
  'zoom embed',
  'zoom output',
  'zoom reset',
  'select B0.q.w',
  'select B1.mlp0.w',
  'select token',
  'vectors toggle',
  'contours 10',
  'pins toggle',
  'glimmer toggle',
  'drawer toggle',
  'buf 1',
  'buf 2',
  'buf 3',
  'reset',
  'help',
];

export function parseCommand(raw: string, numLayers = 2): ParsedCommand {
  const cleaned = raw.trim().replace(/^:+/, '').trim();
  if (!cleaned) {
    return { type: 'error', message: 'Empty command. Try :help' };
  }

  const parts = cleaned.split(/\s+/);
  const cmd = parts[0].toLowerCase();
  const arg1 = parts[1]?.toLowerCase() ?? '';
  const arg2 = parts[2]?.toLowerCase() ?? '';

  if (cmd === 'glimmer' || cmd === 'companion' || cmd === 'pet') {
    if (arg1 === 'on' || arg1 === '1') return { type: 'glimmer', value: 'on' };
    if (arg1 === 'off' || arg1 === '0') return { type: 'glimmer', value: 'off' };
    if (!arg1 || arg1 === 'toggle') return { type: 'glimmer', value: 'toggle' };
    return { type: 'error', message: 'Expected :glimmer on | off | toggle' };
  }

  if (cmd === 'exp' || cmd === 'experiment' || cmd === 'e') {
    if (arg1.startsWith('train') || arg1.startsWith('traj') || arg1 === 'seq') {
      return { type: 'experiment', id: 'training-sequence' };
    }
    if (arg1.startsWith('uni')) return { type: 'experiment', id: 'uniform-shift' };
    if (arg1.startsWith('loc') || arg1.startsWith('patch')) {
      return { type: 'experiment', id: 'localized-patch' };
    }
    if (arg1.startsWith('sign') || arg1.startsWith('flip') || arg1.startsWith('rev')) {
      return { type: 'experiment', id: 'sign-reversals' };
    }
    if (arg1.startsWith('spar') || arg1.startsWith('spike')) {
      return { type: 'experiment', id: 'sparse-spikes' };
    }
    if (arg1.startsWith('dist') || arg1.startsWith('drift')) {
      return { type: 'experiment', id: 'distributed-drift' };
    }
    if (arg1.startsWith('coh') || arg1.startsWith('pat') || arg1.startsWith('wave')) {
      return { type: 'experiment', id: 'coherent-patterns' };
    }
    if (arg1.startsWith('ident') || arg1 === 'null' || arg1 === 'zero') {
      return { type: 'experiment', id: 'identical-null' };
    }
    return {
      type: 'error',
      message:
        'Unknown experiment. Expected: training-sequence | uniform-shift | localized-patch | sign-reversals | sparse-spikes | distributed-drift | coherent-patterns | identical-null',
    };
  }

  if (cmd === 'alpha' || cmd === 't' || cmd === 'scrub') {
    const v = Number(arg1);
    if (!Number.isFinite(v) || v < 0 || v > 1) {
      return { type: 'error', message: 'Expected :alpha <0.0..1.0>' };
    }
    return { type: 'alpha', value: v };
  }

  if (cmd === 'play' || cmd === 'anim') {
    if (arg1 === 'fwd' || arg1 === 'forward' || arg1 === '') return { type: 'play', mode: 'forward' };
    if (arg1 === 'rev' || arg1 === 'reverse' || arg1 === 'back') return { type: 'play', mode: 'reverse' };
    if (arg1 === 'loop' || arg1 === 'pingpong' || arg1 === 'bounce') return { type: 'play', mode: 'pingpong' };
    if (arg1 === 'stop' || arg1 === 'pause' || arg1 === 'off') return { type: 'play', mode: 'paused' };
    return { type: 'error', message: 'Expected :play forward | reverse | pingpong | stop' };
  }

  if (cmd === 'step' || cmd === 'steps') {
    const a = Number(arg1);
    const b = Number(arg2);
    if (!Number.isFinite(a) || !Number.isFinite(b) || a < 0 || a > 3000 || b < 0 || b > 3000) {
      return { type: 'error', message: 'Expected :step <0..3000> <0..3000> (multiples of 10)' };
    }
    return {
      type: 'steps',
      stepA: Math.round(a / 10) * 10,
      stepB: Math.round(b / 10) * 10,
    };
  }

  if (cmd === 'deform' || cmd === 'relief' || cmd === 'd') {
    if (arg1 === 'relief' || arg1 === 'hybrid') return { type: 'deform', mode: 'relief' };
    if (arg1 === 'bipolar-delta' || arg1 === 'bipolar' || arg1 === 'delta') {
      return { type: 'deform', mode: 'bipolar-delta' };
    }
    if (arg1 === 'state-height' || arg1 === 'state' || arg1 === 'height') {
      return { type: 'deform', mode: 'state-height' };
    }
    return {
      type: 'error',
      message: 'Expected :deform relief | bipolar-delta | state-height',
    };
  }

  if (cmd === 'vectors' || cmd === 'vec' || cmd === 'stems') {
    if (arg1 === 'on' || arg1 === '1') return { type: 'vectors', value: 'on' };
    if (arg1 === 'off' || arg1 === '0') return { type: 'vectors', value: 'off' };
    return { type: 'vectors', value: 'toggle' };
  }

  if (cmd === 'planet' || cmd === 'mlp-planet' || cmd === 'planetary') {
    if (arg1 === 'off' || arg1 === 'atlas' || arg1 === 'exit') {
      return { type: 'representation', mode: 'atlas' };
    }
    let blockIndex: number | undefined;
    let altitude: 'universe' | 'orbit' | 'mantle' | 'core' | undefined;
    for (const token of [arg1, arg2]) {
      if (!token) continue;
      if (token === 'universe' || token === 'orbit' || token === 'mantle' || token === 'core') {
        altitude = token;
      } else {
        const num = Number(token.replace(/^[bl]/i, ''));
        if (Number.isInteger(num) && num >= 0 && num < numLayers) {
          blockIndex = num;
        }
      }
    }
    return { type: 'representation', mode: 'mlp-planet', blockIndex, altitude };
  }

  if (cmd === 'atlas') {
    return { type: 'representation', mode: 'atlas' };
  }

  if (cmd === 'layout' || cmd === 'l') {
    if (arg1 === 'planet' || arg1 === 'mlp-planet' || arg1 === 'mlp') {
      return { type: 'representation', mode: 'mlp-planet' };
    }
    if (arg1 === 'wall' || arg1 === 'terrain' || arg1 === 'table') return { type: 'layout', mode: 'wall' };
    if (arg1 === 'spine' || arg1 === 'stack' || arg1 === 'pods') return { type: 'layout', mode: 'spine' };
    if (arg1 === 'curtain' || arg1 === 'ribbons') return { type: 'layout', mode: 'curtain' };
    if (arg1 === 'torus' || arg1 === 'core') return { type: 'layout', mode: 'torus' };
    if (arg1 === 'scatter' || arg1 === 'phase' || arg1 === 'cloud') return { type: 'layout', mode: 'scatter' };
    return {
      type: 'error',
      message: `Unknown layout "${arg1}". Expected: wall | spine | curtain | torus | scatter | planet`,
    };
  }

  if (cmd === 'shade' || cmd === 'shader' || cmd === 's') {
    if (arg1 === 'delta-flow' || arg1 === 'delta' || arg1 === 'flow') {
      return { type: 'shade', mode: 'delta-flow' };
    }
    if (arg1 === 'state-echo' || arg1 === 'state' || arg1 === 'echo') {
      return { type: 'shade', mode: 'state-echo' };
    }
    if (arg1 === 'sign-crossing' || arg1 === 'sign' || arg1 === 'flip' || arg1 === 'crossing') {
      return { type: 'shade', mode: 'sign-crossing' };
    }
    if (arg1 === 'coherence-field' || arg1 === 'coherence' || arg1 === 'coh') {
      return { type: 'shade', mode: 'coherence-field' };
    }
    if (arg1 === 'tensor-energy' || arg1 === 'energy' || arg1 === 'tensor') {
      return { type: 'shade', mode: 'tensor-energy' };
    }
    return {
      type: 'error',
      message:
        `Unknown shader "${arg1}". Expected: delta-flow | state-echo | sign-crossing | coherence-field | tensor-energy`,
    };
  }

  if (cmd === 'contours' || cmd === 'contour' || cmd === 'c') {
    const num = Number(arg1);
    if (!Number.isFinite(num) || num < 0 || num > 60) {
      return { type: 'error', message: 'Expected :contours <0..60>' };
    }
    return { type: 'contours', count: Math.round(num) };
  }

  if (cmd === 'zoom' || cmd === 'z') {
    if (arg1 === 'reset' || arg1 === 'all' || arg1 === 'out') {
      return { type: 'zoom_reset' };
    }
    const targetToken = arg1 === 'layer' || arg1 === 'block' ? arg2 : arg1;
    if (targetToken === 'embed' || targetToken === 'token' || targetToken === 'pos') {
      return { type: 'zoom_layer', layer: -1 };
    }
    if (targetToken === 'output' || targetToken === 'out' || targetToken === 'lm_head' || targetToken === 'head') {
      return { type: 'zoom_layer', layer: numLayers };
    }
    const numStr = targetToken.replace(/^[lb]/i, '');
    const layerNum = Number(numStr);
    if (Number.isInteger(layerNum) && layerNum >= 0 && layerNum < numLayers) {
      return { type: 'zoom_layer', layer: layerNum };
    }
    return {
      type: 'error',
      message: `Expected :zoom layer <0..${numLayers - 1}|embed|output> or :zoom reset`,
    };
  }

  if (cmd === 'reset' || cmd === 'r') {
    return { type: 'zoom_reset' };
  }

  if (cmd === 'select' || cmd === 'sel' || cmd === 'inspect' || cmd === 'hexdump') {
    const q = parts.slice(1).join(' ');
    if (!q) return { type: 'error', message: 'Expected :select <tensor> (e.g. :select B0.q.w)' };
    return { type: 'select_tensor', query: q };
  }

  if (cmd === 'pins' || cmd === 'pin') {
    if (arg1 === 'on' || arg1 === '1') return { type: 'pins', value: 'on' };
    if (arg1 === 'off' || arg1 === '0') return { type: 'pins', value: 'off' };
    return { type: 'pins', value: 'toggle' };
  }

  if (cmd === 'drawer' || cmd === 'drawers' || cmd === 'copen') {
    if (arg1 === 'open' || arg1 === 'on' || cmd === 'copen') return { type: 'drawer', value: 'open' };
    if (arg1 === 'close' || arg1 === 'off') return { type: 'drawer', value: 'close' };
    return { type: 'drawer', value: 'toggle' };
  }

  if (cmd === 'buf' || cmd === 'b') {
    if (arg1 === '1' || arg1.includes('model')) return { type: 'buf', tab: 'model' };
    if (arg1 === '2' || arg1.includes('atlas') || arg1.includes('glsl')) {
      return { type: 'buf', tab: 'shader' };
    }
    if (arg1 === '3' || arg1.includes('delta') || arg1.includes('out')) return { type: 'buf', tab: 'outliers' };
    return { type: 'error', message: 'Expected :buf <1|2|3>' };
  }

  if (cmd === 'help' || cmd === 'h' || cmd === '?') {
    return { type: 'help' };
  }

  return { type: 'error', message: `E492: Not an editor command: :${cleaned} (try :help)` };
}
