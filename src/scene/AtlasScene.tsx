import React, { useCallback, useEffect, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import gsap from 'gsap';
import type { TemporalCheckpointPair } from '../data';
import type { CameraPreset, LayoutMode, LayoutResult } from './layouts';
import type { DeformMode, ShadeMode } from './shader';
import { AtlasMesh, type DeltaGainMode } from './AtlasMesh';

export interface CameraTelemetry {
  distance: number;
  yawDeg: number;
  pitchDeg: number;
  fps: number;
}

export interface CameraFlightRequest {
  id: number;
  position: [number, number, number];
  target: [number, number, number];
  duration?: number;
}

export interface AtlasSceneProps {
  pair: TemporalCheckpointPair;
  layoutSourceKey: string;
  layout: LayoutMode;
  shadeMode: ShadeMode;
  deformMode: DeformMode;
  gainMode: DeltaGainMode;
  alpha: number;
  alphaRef: React.MutableRefObject<number>;
  direction: 1 | -1;
  contours: number;
  selectedTileIndex: number;
  hoveredTileIndex: number | null;
  focusedLayer: number | null;
  expandedLayer: number | null;
  showLandmarkPins: boolean;
  showDeltaVectors: boolean;
  showGlimmer: boolean;
  cameraFlight: CameraFlightRequest | null;
  onSelectTile: (tileIndex: number) => void;
  onHoverTile: (tileIndex: number | null) => void;
  onLayoutComputed: (result: LayoutResult) => void;
  onMorphProgress: (progress: number) => void;
  onCameraTelemetry: (telemetry: CameraTelemetry) => void;
}

interface CameraRigProps {
  flight: CameraFlightRequest | null;
  initialPreset: CameraPreset;
  focusTarget: React.MutableRefObject<THREE.Vector3>;
  onTelemetry: (t: CameraTelemetry) => void;
}

const CameraRig: React.FC<CameraRigProps> = ({ flight, initialPreset, focusTarget, onTelemetry }) => {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const flightTweenRef = useRef<gsap.core.Timeline | null>(null);
  const lastTelemetryRef = useRef(0);
  const fpsAccumRef = useRef({ frames: 0, time: 0, fps: 60 });

  useEffect(() => {
    camera.position.set(...initialPreset.position);
    if (controlsRef.current) {
      controlsRef.current.target.set(...initialPreset.target);
      controlsRef.current.update();
    }
  }, []);

  useEffect(() => {
    if (!flight || !controlsRef.current) return;
    const ctrl = controlsRef.current;
    if (flightTweenRef.current) flightTweenRef.current.kill();

    const dur = flight.duration ?? 1.05;
    const tl = gsap.timeline();
    tl.to(
      camera.position,
      {
        x: flight.position[0],
        y: flight.position[1],
        z: flight.position[2],
        duration: dur,
        ease: 'power3.inOut',
      },
      0
    );
    tl.to(
      ctrl.target,
      {
        x: flight.target[0],
        y: flight.target[1],
        z: flight.target[2],
        duration: dur,
        ease: 'power3.inOut',
        onUpdate: () => {
          ctrl.update();
        },
      },
      0
    );
    flightTweenRef.current = tl;
  }, [flight, camera]);

  useFrame((state, delta) => {
    const f = fpsAccumRef.current;
    f.frames += 1;
    f.time += delta;
    if (f.time >= 0.45) {
      f.fps = Math.round(f.frames / f.time);
      f.frames = 0;
      f.time = 0;
    }

    const ctrl = controlsRef.current;
    if (ctrl) focusTarget.current.copy(ctrl.target);

    const now = state.clock.elapsedTime;
    if (now - lastTelemetryRef.current < 0.14) return;
    lastTelemetryRef.current = now;

    const tgt = ctrl ? ctrl.target : focusTarget.current;
    const offset = camera.position.clone().sub(tgt);
    const distance = offset.length();
    const yawDeg = ((Math.atan2(offset.x, offset.z) * 180) / Math.PI + 360) % 360;
    const horiz = Math.sqrt(offset.x * offset.x + offset.z * offset.z);
    const pitchDeg = (Math.atan2(offset.y, horiz) * 180) / Math.PI;

    onTelemetry({
      distance,
      yawDeg,
      pitchDeg,
      fps: f.fps,
    });
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      rotateSpeed={0.72}
      zoomSpeed={0.95}
      panSpeed={0.85}
      minDistance={3.0}
      maxDistance={125}
    />
  );
};

export const AtlasScene: React.FC<AtlasSceneProps> = ({
  pair,
  layoutSourceKey,
  layout,
  shadeMode,
  deformMode,
  gainMode,
  alpha,
  alphaRef,
  direction,
  contours,
  selectedTileIndex,
  hoveredTileIndex,
  focusedLayer,
  expandedLayer,
  showLandmarkPins,
  showDeltaVectors,
  showGlimmer,
  cameraFlight,
  onSelectTile,
  onHoverTile,
  onLayoutComputed,
  onMorphProgress,
  onCameraTelemetry,
}) => {
  const initialPreset: CameraPreset = {
    position: [0, 34, 42],
    target: [0, 0, 1],
  };
  const focusTargetRef = useRef(new THREE.Vector3(...initialPreset.target));

  const handleCreated = useCallback(({ gl }: { gl: THREE.WebGLRenderer }) => {
    gl.setClearColor(new THREE.Color('#070a0f'), 1);
  }, []);

  return (
    <div className="atlas-canvas-wrap">
      <Canvas
        dpr={[1, 2]}
        camera={{ fov: 44, near: 0.2, far: 320, position: initialPreset.position }}
        gl={{
          antialias: true,
          powerPreference: 'high-performance',
          alpha: false,
        }}
        onCreated={handleCreated}
      >
        <color attach="background" args={['#070a0f']} />
        <fog attach="fog" args={['#070a0f', 82, 180]} />

        {(layout === 'wall' || layout === 'torus') && (
          <gridHelper
            args={[96, 48, '#172332', '#0d1520']}
            position={[0, layout === 'torus' ? -10.2 : -1.35, 0]}
          />
        )}

        <CameraRig
          flight={cameraFlight}
          initialPreset={initialPreset}
          focusTarget={focusTargetRef}
          onTelemetry={onCameraTelemetry}
        />

        <AtlasMesh
          pair={pair}
          layoutSourceKey={layoutSourceKey}
          layout={layout}
          shadeMode={shadeMode}
          deformMode={deformMode}
          gainMode={gainMode}
          alpha={alpha}
          alphaRef={alphaRef}
          direction={direction}
          contours={contours}
          selectedTileIndex={selectedTileIndex}
          hoveredTileIndex={hoveredTileIndex}
          focusedLayer={focusedLayer}
          expandedLayer={expandedLayer}
          showLandmarkPins={showLandmarkPins}
          showDeltaVectors={showDeltaVectors}
          showGlimmer={showGlimmer}
          focusTarget={focusTargetRef}
          onSelectTile={onSelectTile}
          onHoverTile={onHoverTile}
          onLayoutComputed={onLayoutComputed}
          onMorphProgress={onMorphProgress}
        />

      </Canvas>
    </div>
  );
};
