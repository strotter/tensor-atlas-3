import React, { useEffect, useMemo, useRef, useState } from 'react';
import { COMMAND_SUGGESTIONS } from './commands';

export interface CommandLineProps {
  statusMessage: string;
  statusKind: 'info' | 'ok' | 'error';
  onExecute: (raw: string) => void;
}

export const CommandLine: React.FC<CommandLineProps> = ({
  statusMessage,
  statusKind,
  onExecute,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [focused, setFocused] = useState(false);
  const [value, setValue] = useState('');
  const [history, setHistory] = useState<string[]>([
    'exp sign-reversals',
    'shade sign-crossing',
    'deform bipolar-delta',
    'play pingpong',
  ]);
  const [histIdx, setHistIdx] = useState(-1);

  const suggestion = useMemo(() => {
    const q = value.trim().replace(/^:+/, '').toLowerCase();
    if (!q) return '';
    return COMMAND_SUGGESTIONS.find((s) => s.startsWith(q) && s !== q) ?? '';
  }, [value]);

  useEffect(() => {
    const onGlobalKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA');

      if (!inInput && (e.key === ':' || e.key === '/')) {
        e.preventDefault();
        setValue('');
        setHistIdx(-1);
        inputRef.current?.focus();
      }
    };
    window.addEventListener('keydown', onGlobalKeyDown);
    return () => window.removeEventListener('keydown', onGlobalKeyDown);
  }, []);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      setValue('');
      inputRef.current?.blur();
      return;
    }
    if (e.key === 'Tab') {
      if (suggestion) {
        e.preventDefault();
        setValue(suggestion);
      }
      return;
    }
    if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (history.length === 0) return;
      const next = histIdx < 0 ? history.length - 1 : Math.max(0, histIdx - 1);
      setHistIdx(next);
      setValue(history[next]);
      return;
    }
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (histIdx < 0) return;
      if (histIdx >= history.length - 1) {
        setHistIdx(-1);
        setValue('');
      } else {
        const next = histIdx + 1;
        setHistIdx(next);
        setValue(history[next]);
      }
      return;
    }
    if (e.key === 'Enter') {
      e.preventDefault();
      const trimmed = value.trim().replace(/^:+/, '').trim();
      if (trimmed) {
        setHistory((prev) => [...prev.slice(-24), trimmed]);
        onExecute(trimmed);
      }
      setValue('');
      setHistIdx(-1);
      inputRef.current?.blur();
    }
  };

  return (
    <footer className="cmdline">
      <div className={`cmd-mode ${focused ? 'cmd-mode--insert' : ''}`}>
        {focused ? 'COMMAND' : 'NORMAL'}
      </div>

      <div className="cmd-input-wrap" onClick={() => inputRef.current?.focus()}>
        <span className="cmd-colon">:</span>
        <input
          ref={inputRef}
          type="text"
          className="cmd-input"
          value={value}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onChange={(e) => {
            setValue(e.target.value);
            setHistIdx(-1);
          }}
          onKeyDown={handleKeyDown}
          placeholder="exp sign-reversals | shade coherence-field | deform bipolar-delta | play pingpong | step 400 1600 | glimmer toggle | help"
          aria-label="Vi command line"
          spellCheck={false}
          autoComplete="off"
        />
        {focused && suggestion && (
          <span className="cmd-ghost" aria-hidden="true">
            Tab → :{suggestion}
          </span>
        )}
      </div>

      <div className={`cmd-status cmd-status--${statusKind}`}>{statusMessage}</div>
    </footer>
  );
};
