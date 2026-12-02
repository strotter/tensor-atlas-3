import type { LayoutMode, ShadeMode } from '../scene';

export type BufferTab = 'model' | 'shader' | 'outliers';

export type ParsedCommand =
  | { type: 'layout'; mode: LayoutMode }
  | { type: 'shade'; mode: ShadeMode }
  | { type: 'contours'; count: number }
  | { type: 'zoom_layer'; layer: number }
  | { type: 'zoom_reset' }
  | { type: 'select_tensor'; query: string }
  | { type: 'pins'; value: 'on' | 'off' | 'toggle' }
  | { type: 'drawer'; value: 'open' | 'close' | 'toggle' }
  | { type: 'buf'; tab: BufferTab }
  | { type: 'help' }
  | { type: 'error'; message: string };

export const COMMAND_SUGGESTIONS = [
  'layout wall',
  'layout spine',
  'layout curtain',
  'layout torus',
  'layout scatter',
  'layout radial-fan',
  'shade hypso',
  'shade bf16-lattice',
  'shade outlier-xray',
  'shade sign-polarity',
  'contours 10',
  'contours 20',
  'contours 0',
  'zoom layer 27',
  'zoom layer 26',
  'zoom layer 0',
  'zoom reset',
  'select L27.gate',
  'select L27.post_ln',
  'pins toggle',
  'drawer toggle',
  'buf 1',
  'buf 2',
  'buf 3',
  'reset',
  'help',
];

export function parseCommand(raw: string): ParsedCommand {
  const cleaned = raw.trim().replace(/^:+/, '').trim();
  if (!cleaned) {
    return { type: 'error', message: 'Empty command. Try :help' };
  }

  const parts = cleaned.split(/\s+/);
  const cmd = parts[0].toLowerCase();
  const arg1 = parts[1]?.toLowerCase() ?? '';
  const arg2 = parts[2]?.toLowerCase() ?? '';

  if (cmd === 'layout' || cmd === 'l') {
    if (arg1 === 'wall' || arg1 === 'terrain') return { type: 'layout', mode: 'wall' };
    if (arg1 === 'spine' || arg1 === 'pods') return { type: 'layout', mode: 'spine' };
    if (arg1 === 'curtain' || arg1 === 'ribbons') return { type: 'layout', mode: 'curtain' };
    if (arg1 === 'torus' || arg1 === 'radial-fan' || arg1 === 'radial' || arg1 === 'core') {
      return { type: 'layout', mode: 'torus' };
    }
    if (arg1 === 'scatter' || arg1 === 'cloud' || arg1 === 'spectral') {
      return { type: 'layout', mode: 'scatter' };
    }
    return {
      type: 'error',
      message: `Unknown layout "${arg1}". Expected: wall | spine | curtain | torus | scatter | radial-fan`,
    };
  }

  if (cmd === 'shade' || cmd === 'shader' || cmd === 's') {
    if (arg1 === 'hypso' || arg1 === 'terrain') return { type: 'shade', mode: 'hypso' };
    if (arg1 === 'bf16-lattice' || arg1 === 'lattice' || arg1 === 'bf16' || arg1 === 'metal') {
      return { type: 'shade', mode: 'bf16-lattice' };
    }
    if (arg1 === 'outlier-xray' || arg1 === 'xray' || arg1 === 'outlier') {
      return { type: 'shade', mode: 'outlier-xray' };
    }
    if (arg1 === 'sign-polarity' || arg1 === 'sign' || arg1 === 'polarity' || arg1 === 'bipolar') {
      return { type: 'shade', mode: 'sign-polarity' };
    }
    return {
      type: 'error',
      message: `Unknown shader "${arg1}". Expected: hypso | bf16-lattice | outlier-xray | sign-polarity`,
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
    const targetToken = arg1 === 'layer' ? arg2 : arg1;
    if (targetToken === 'embed' || targetToken === 'embed_tokens') {
      return { type: 'zoom_layer', layer: -1 };
    }
    if (targetToken === 'lm_head' || targetToken === 'head') {
      return { type: 'zoom_layer', layer: 28 };
    }
    const numStr = targetToken.replace(/^l/i, '');
    const layerNum = Number(numStr);
    if (Number.isInteger(layerNum) && layerNum >= 0 && layerNum <= 27) {
      return { type: 'zoom_layer', layer: layerNum };
    }
    return {
      type: 'error',
      message: 'Expected :zoom layer <0..27|embed|lm_head> or :zoom reset',
    };
  }

  if (cmd === 'reset' || cmd === 'r') {
    return { type: 'zoom_reset' };
  }

  if (cmd === 'select' || cmd === 'sel' || cmd === 'hexdump') {
    const q = parts.slice(1).join(' ');
    if (!q) return { type: 'error', message: 'Expected :select <tensor> (e.g. :select L27.gate)' };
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
    if (arg1 === '3' || arg1.includes('out')) return { type: 'buf', tab: 'outliers' };
    return { type: 'error', message: 'Expected :buf <1|2|3>' };
  }

  if (cmd === 'help' || cmd === 'h' || cmd === '?') {
    return { type: 'help' };
  }

  return { type: 'error', message: `E492: Not an editor command: :${cleaned} (try :help)` };
}
