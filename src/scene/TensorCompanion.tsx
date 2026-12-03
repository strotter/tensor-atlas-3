import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { useFrame, useThree } from '@react-three/fiber';
import type { TemporalCheckpointPair, TemporalElementView, TemporalTensorStats } from '../data';
import type { LayoutResult } from './layouts';

interface TensorCompanionProps {
  pair: TemporalCheckpointPair;
  layout: LayoutResult;
  morphProgress: React.MutableRefObject<{ value: number }>;
  focusTarget: React.MutableRefObject<THREE.Vector3>;
  selected: TemporalElementView | null;
  hovered: TemporalElementView | null;
}

interface CuriosityTarget {
  position: THREE.Vector3;
  signedDelta: number;
  coherence: number;
  signFlipCount: number;
  energy: number;
  phase: number;
}

interface CompanionMotion {
  mode: 'follow' | 'explore' | 'react';
  initialized: boolean;
  nextExploreAt: number;
  visitUntil: number;
  visit: CuriosityTarget | null;
  originFocus: THREE.Vector3;
  previousSelected: number | null;
  previousHovered: number | null;
  reactionUntil: number;
  reactionIndex: number | null;
  pulseUntil: number;
  seed: number;
}

const noRaycast: THREE.Object3D['raycast'] = () => undefined;

function hashSeed(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index++) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function nextRandom(motion: CompanionMotion): number {
  motion.seed = (Math.imul(motion.seed, 1664525) + 1013904223) >>> 0;
  return motion.seed / 0x1_0000_0000;
}

function makeCuriosityTargets(
  pair: TemporalCheckpointPair,
  layout: LayoutResult
): CuriosityTarget[] {
  if (pair.summary.isIdentical || pair.summary.globalMaxAbsDelta < 1e-5) return [];

  const targets: CuriosityTarget[] = [];
  const topTensors = pair.getTopChangedTensors(12);

  topTensors.forEach((stats: TemporalTensorStats, index) => {
    const position = layout.tensorCenters.get(stats.tensorId);
    if (!position || stats.maxAbsDelta < 1e-6) return;
    targets.push({
      position: new THREE.Vector3(...position),
      signedDelta: stats.signedPeakDelta,
      coherence: stats.meanCoherence,
      signFlipCount: stats.signFlipCount,
      energy: stats.normalizedEnergy,
      phase: index * 1.73,
    });
  });

  layout.anchors.slice(0, 14).forEach((anchor, index) => {
    targets.push({
      position: new THREE.Vector3(...anchor.position),
      signedDelta: 0,
      coherence: 0.35,
      signFlipCount: 0,
      energy: 0.12,
      phase: index * 2.11 + 0.5,
    });
  });

  return targets;
}

function getTilePosition(layout: LayoutResult, view: TemporalElementView, target: THREE.Vector3): THREE.Vector3 {
  const offset = view.globalIndex * 3;
  return target.set(
    layout.positions[offset] ?? 0,
    layout.positions[offset + 1] ?? 0,
    layout.positions[offset + 2] ?? 0
  );
}

/** A small, non-interactive scene creature that follows the camera and explores nearby tensors. */
export const TensorCompanion: React.FC<TensorCompanionProps> = ({
  pair,
  layout,
  morphProgress,
  focusTarget,
  selected,
  hovered,
}) => {
  const rootRef = useRef<THREE.Group>(null);
  const ringRef = useRef<THREE.Mesh>(null);
  const pulseRingRef = useRef<THREE.Mesh>(null);
  const leftFinRef = useRef<THREE.Mesh>(null);
  const rightFinRef = useRef<THREE.Mesh>(null);
  const moteARef = useRef<THREE.Mesh>(null);
  const moteBRef = useRef<THREE.Mesh>(null);
  const coreMaterialRef = useRef<THREE.MeshStandardMaterial>(null);
  const shellMaterialRef = useRef<THREE.MeshBasicMaterial>(null);
  const pulseMaterialRef = useRef<THREE.MeshBasicMaterial>(null);
  const colorRef = useRef(new THREE.Color());
  const white = useMemo(() => new THREE.Color('#ffffff'), []);
  const [reducedMotion, setReducedMotion] = useState(false);
  const { camera } = useThree();

  const targets = useMemo(() => makeCuriosityTargets(pair, layout), [pair, layout]);
  const previousPairRef = useRef(pair);
  const motionRef = useRef<CompanionMotion | null>(null);
  if (!motionRef.current) {
    motionRef.current = {
      mode: 'follow',
      initialized: false,
      nextExploreAt: 7,
      visitUntil: 0,
      visit: null,
      originFocus: new THREE.Vector3(),
      previousSelected: selected?.globalIndex ?? null,
      previousHovered: hovered?.globalIndex ?? null,
      reactionUntil: 0,
      reactionIndex: null,
      pulseUntil: 0,
      seed: hashSeed(`${pair.summary.experimentId}:${pair.summary.stepA}:${pair.summary.stepB}`),
    };
  }

  const cameraForward = useMemo(() => new THREE.Vector3(), []);
  const cameraRight = useMemo(() => new THREE.Vector3(), []);
  const cameraUp = useMemo(() => new THREE.Vector3(), []);
  const focus = useMemo(() => new THREE.Vector3(), []);
  const followPoint = useMemo(() => new THREE.Vector3(), []);
  const targetPoint = useMemo(() => new THREE.Vector3(), []);
  const subjectPoint = useMemo(() => new THREE.Vector3(), []);

  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)');
    const sync = () => setReducedMotion(query.matches);
    sync();
    query.addEventListener('change', sync);
    return () => query.removeEventListener('change', sync);
  }, []);

  useFrame((state, delta) => {
    const root = rootRef.current;
    const motion = motionRef.current;
    if (!root || !motion) return;

    const dt = Math.min(delta, 0.05);
    const now = state.clock.elapsedTime;
    const isMorphing = morphProgress.current.value < 0.985;
    focus.copy(focusTarget.current);
    camera.getWorldDirection(cameraForward);
    cameraRight.set(1, 0, 0).applyQuaternion(camera.quaternion).normalize();
    cameraUp.set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();

    const cameraDistance = camera.position.distanceTo(focus);
    const tether = THREE.MathUtils.clamp(cameraDistance * 0.22, 2.2, 9.5);
    followPoint
      .copy(focus)
      .addScaledVector(cameraForward, -tether)
      .addScaledVector(cameraRight, 2.05)
      .addScaledVector(cameraUp, 1.35 + (reducedMotion ? 0 : Math.sin(now * 1.1) * 0.2));

    const selectedIndex = selected?.globalIndex ?? null;
    const hoveredIndex = hovered?.globalIndex ?? null;
    if (previousPairRef.current !== pair) {
      previousPairRef.current = pair;
      motion.seed = hashSeed(`${pair.summary.experimentId}:${pair.summary.stepA}:${pair.summary.stepB}`);
      motion.mode = 'follow';
      motion.visit = null;
      motion.nextExploreAt = now + 1.2;
      if (selectedIndex !== null) {
        motion.reactionIndex = selectedIndex;
        motion.reactionUntil = now + 2.4;
      }
      if (selected?.signFlip || (selected?.absDelta ?? 0) > pair.summary.p95AbsDelta * 0.7) {
        motion.pulseUntil = now + 1.25;
      }
    }
    if (selectedIndex !== motion.previousSelected) {
      motion.previousSelected = selectedIndex;
      if (selectedIndex !== null) {
        motion.reactionIndex = selectedIndex;
        motion.reactionUntil = now + 3.2;
        if (selected?.signFlip || (selected?.absDelta ?? 0) > pair.summary.p95AbsDelta * 0.7) {
          motion.pulseUntil = now + 1.25;
        }
      }
    }
    if (hoveredIndex !== motion.previousHovered) {
      motion.previousHovered = hoveredIndex;
      if (hoveredIndex !== null) {
        motion.reactionIndex = hoveredIndex;
        motion.reactionUntil = now + 2.4;
        if (hovered?.signFlip || (hovered?.absDelta ?? 0) > pair.summary.p95AbsDelta * 0.7) {
          motion.pulseUntil = now + 1.25;
        }
      }
    }

    const subject = hovered ?? (
      selected && selected.globalIndex === motion.reactionIndex && now < motion.reactionUntil
        ? selected
        : null
    );
    const activeSubject = reducedMotion ? null : subject;

    if (reducedMotion) {
      motion.mode = 'follow';
      motion.visit = null;
    } else if (isMorphing) {
      motion.mode = 'follow';
      motion.visit = null;
      motion.nextExploreAt = now + 4.5;
    } else if (activeSubject) {
      motion.mode = 'react';
      motion.visit = null;
    } else if (motion.mode === 'react') {
      motion.mode = 'follow';
      motion.reactionIndex = null;
      motion.nextExploreAt = now + 3.0;
    }

    const maxRange = THREE.MathUtils.clamp(cameraDistance * 0.72, 9, 27);
    if (
      motion.mode === 'explore' &&
      (now >= motion.visitUntil ||
        !motion.visit ||
        motion.visit.position.distanceTo(focus) > maxRange * 1.25 ||
        motion.originFocus.distanceTo(focus) > Math.max(8, maxRange * 0.6))
    ) {
      motion.mode = 'follow';
      motion.visit = null;
      motion.nextExploreAt = now + 4 + nextRandom(motion) * 4;
    }

    if (!reducedMotion && !isMorphing && !activeSubject && motion.mode === 'follow' && now >= motion.nextExploreAt) {
      const nearby = targets.filter((candidate) => candidate.position.distanceTo(focus) <= maxRange);
      if (nearby.length > 0) {
        const weights = nearby.map((candidate) =>
          0.25 +
          candidate.energy * 1.8 +
          Math.min(candidate.signFlipCount, 5) * 0.16 +
          candidate.coherence * 0.3
        );
        const weightTotal = weights.reduce((sum, weight) => sum + weight, 0);
        let pick = nextRandom(motion) * weightTotal;
        let selectedTarget = nearby[nearby.length - 1];
        for (let index = 0; index < nearby.length; index++) {
          pick -= weights[index];
          if (pick <= 0) {
            selectedTarget = nearby[index];
            break;
          }
        }
        motion.visit = selectedTarget;
        motion.mode = 'explore';
        motion.visitUntil = now + 4.2;
        motion.originFocus.copy(focus);
        if (selectedTarget.signFlipCount > 0 || selectedTarget.energy > 0.82) {
          motion.pulseUntil = now + 1.0;
        }
      } else {
        motion.nextExploreAt = now + 5;
      }
    }

    let gazeTarget: THREE.Vector3 | null = null;
    if (activeSubject && !isMorphing) {
      getTilePosition(layout, activeSubject, subjectPoint);
      targetPoint
        .copy(subjectPoint)
        .addScaledVector(cameraRight, (hovered ? 1.45 : 1.9) + Math.cos(now * 1.3) * 0.2)
        .addScaledVector(cameraUp, (hovered ? 0.85 : 1.25) + Math.sin(now * 1.3) * 0.2)
        .addScaledVector(cameraForward, 0.7);
      gazeTarget = subjectPoint;
    } else if (motion.mode === 'explore' && motion.visit) {
      const visit = motion.visit;
      const orbit = now * 0.8 + visit.phase;
      targetPoint
        .copy(visit.position)
        .addScaledVector(cameraRight, 1.55 + Math.cos(orbit) * 0.42)
        .addScaledVector(cameraUp, 1.15 + Math.sin(orbit * 0.72) * 0.3)
        .addScaledVector(cameraForward, 0.8);
      gazeTarget = visit.position;
    } else {
      targetPoint.copy(followPoint);
    }

    if (!motion.initialized || reducedMotion) {
      root.position.copy(followPoint);
      motion.initialized = true;
    }
    const steering = motion.mode === 'react' ? 3.9 : motion.mode === 'explore' ? 2.15 : 5.2;
    if (!reducedMotion) {
      root.position.x = THREE.MathUtils.damp(root.position.x, targetPoint.x, steering, dt);
      root.position.y = THREE.MathUtils.damp(
        root.position.y,
        targetPoint.y + Math.sin(now * 1.8) * 0.12,
        steering,
        dt
      );
      root.position.z = THREE.MathUtils.damp(root.position.z, targetPoint.z, steering, dt);
    }
    root.lookAt(gazeTarget ?? camera.position);

    const pulse =
      motion.pulseUntil > now ? Math.max(0, 1 - (motion.pulseUntil - now) / 1.25) : 0;
    if (motion.pulseUntil <= now) motion.pulseUntil = 0;
    const pulseWave = pulse > 0 ? Math.sin(pulse * Math.PI * 3.2) * 0.5 + 0.5 : 0;
    const energeticSubject = activeSubject ?? null;
    const visit = motion.visit;
    const isFlip = energeticSubject?.signFlip || (!energeticSubject && (visit?.signFlipCount ?? 0) > 0);
    const signedDelta = energeticSubject?.delta ?? visit?.signedDelta ?? 0;
    const coherence = energeticSubject?.coherence ?? visit?.coherence ?? pair.summary.meanActiveCoherence;
    const glow = colorRef.current;
    if (isFlip) glow.set('#ff76df');
    else if (pair.summary.isIdentical || pair.summary.globalMaxAbsDelta < 1e-5) glow.set('#8eb8b8');
    else if (signedDelta > 1e-5) glow.set('#ffd18a');
    else if (signedDelta < -1e-5) glow.set('#68dbff');
    else if (coherence > 0.72) glow.set('#9df2d0');
    else glow.set('#76e9ed');

    if (coreMaterialRef.current) {
      coreMaterialRef.current.color.copy(glow).lerp(white, 0.34);
      coreMaterialRef.current.emissive.copy(glow);
      const quiet = pair.summary.isIdentical || pair.summary.globalMaxAbsDelta < 1e-5;
      coreMaterialRef.current.emissiveIntensity = (quiet ? 0.35 : 1.0) + pulseWave * (quiet ? 0.25 : 1.35);
    }
    if (shellMaterialRef.current) {
      shellMaterialRef.current.color.copy(glow);
      shellMaterialRef.current.opacity = 0.14 + pulseWave * 0.12;
    }
    if (ringRef.current) {
      if (!reducedMotion) {
        ringRef.current.rotation.z += dt * (motion.mode === 'react' ? 1.05 : 0.38);
        ringRef.current.rotation.x = Math.sin(now * 0.65) * 0.24;
        ringRef.current.scale.setScalar(1 + Math.sin(now * 1.4) * 0.035 + pulseWave * 0.18);
      } else {
        ringRef.current.scale.setScalar(1 + pulseWave * 0.04);
      }
    }
    if (pulseRingRef.current) {
      pulseRingRef.current.visible = pulse > 0;
      pulseRingRef.current.scale.setScalar(0.65 + pulse * 1.35);
    }
    if (pulseMaterialRef.current) {
      pulseMaterialRef.current.opacity = Math.max(0, 0.72 * (1 - pulse));
      pulseMaterialRef.current.color.set(isFlip ? '#ff75df' : signedDelta > 0 ? '#ffd18a' : '#78ddff');
    }
    if (leftFinRef.current && !reducedMotion) leftFinRef.current.rotation.z = Math.sin(now * 3.2) * 0.18 + 0.22;
    if (rightFinRef.current && !reducedMotion) rightFinRef.current.rotation.z = -Math.sin(now * 3.2 + 0.7) * 0.18 - 0.22;
    if (moteARef.current && !reducedMotion) {
      moteARef.current.position.set(Math.cos(now * 1.6) * 0.82, Math.sin(now * 1.6) * 0.42 + 0.1, -0.16);
    }
    if (moteBRef.current && !reducedMotion) {
      moteBRef.current.position.set(Math.cos(now * 1.1 + Math.PI) * 0.76, Math.sin(now * 1.1 + Math.PI) * 0.36 - 0.18, -0.27);
    }
    root.scale.setScalar(
      reducedMotion
        ? 0.96 + pulseWave * 0.025
        : 0.92 + Math.sin(now * 2.0) * 0.035 + pulseWave * 0.12
    );
  });

  return (
    <group ref={rootRef}>
      <mesh raycast={noRaycast} castShadow>
        <icosahedronGeometry args={[0.48, 1]} />
        <meshStandardMaterial
          ref={coreMaterialRef}
          color="#c3ffff"
          emissive="#71edf0"
          emissiveIntensity={1.1}
          metalness={0.24}
          roughness={0.25}
          toneMapped={false}
        />
      </mesh>

      <mesh raycast={noRaycast}>
        <icosahedronGeometry args={[0.66, 1]} />
        <meshBasicMaterial
          ref={shellMaterialRef}
          color="#76e9ed"
          transparent
          opacity={0.16}
          wireframe
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>

      <mesh position={[0, 0, 0.28]} raycast={noRaycast}>
        <sphereGeometry args={[0.2, 16, 12]} />
        <meshBasicMaterial color="#eaffff" toneMapped={false} />
      </mesh>

      <mesh position={[-0.135, 0.12, 0.405]} scale={[0.075, 0.105, 0.045]} raycast={noRaycast}>
        <sphereGeometry args={[1, 12, 10]} />
        <meshBasicMaterial color="#10202a" />
      </mesh>
      <mesh position={[0.135, 0.12, 0.405]} scale={[0.075, 0.105, 0.045]} raycast={noRaycast}>
        <sphereGeometry args={[1, 12, 10]} />
        <meshBasicMaterial color="#10202a" />
      </mesh>
      <mesh position={[-0.15, 0.155, 0.445]} scale={[0.023, 0.03, 0.018]} raycast={noRaycast}>
        <sphereGeometry args={[1, 8, 8]} />
        <meshBasicMaterial color="#ffffff" />
      </mesh>
      <mesh position={[0.12, 0.155, 0.445]} scale={[0.023, 0.03, 0.018]} raycast={noRaycast}>
        <sphereGeometry args={[1, 8, 8]} />
        <meshBasicMaterial color="#ffffff" />
      </mesh>

      <mesh ref={ringRef} rotation={[Math.PI / 2.9, 0, 0]} raycast={noRaycast}>
        <torusGeometry args={[0.78, 0.018, 7, 48]} />
        <meshBasicMaterial color="#8affec" transparent opacity={0.72} toneMapped={false} />
      </mesh>
      <mesh ref={pulseRingRef} rotation={[Math.PI / 2, 0, 0]} visible={false} raycast={noRaycast}>
        <torusGeometry args={[0.78, 0.012, 6, 40]} />
        <meshBasicMaterial
          ref={pulseMaterialRef}
          color="#ff75df"
          transparent
          opacity={0}
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>

      <mesh ref={leftFinRef} position={[-0.48, -0.08, -0.08]} raycast={noRaycast}>
        <tetrahedronGeometry args={[0.2, 0]} />
        <meshStandardMaterial
          color="#79e7df"
          emissive="#3bcacb"
          emissiveIntensity={0.5}
          metalness={0.32}
          roughness={0.28}
        />
      </mesh>
      <mesh ref={rightFinRef} position={[0.48, -0.08, -0.08]} raycast={noRaycast}>
        <tetrahedronGeometry args={[0.2, 0]} />
        <meshStandardMaterial
          color="#a9d7ff"
          emissive="#536ce5"
          emissiveIntensity={0.42}
          metalness={0.32}
          roughness={0.28}
        />
      </mesh>

      <mesh ref={moteARef} position={[0.7, 0.1, -0.16]} raycast={noRaycast}>
        <octahedronGeometry args={[0.105, 0]} />
        <meshStandardMaterial
          color="#fff0b4"
          emissive="#ffd57d"
          emissiveIntensity={1.5}
          toneMapped={false}
        />
      </mesh>
      <mesh ref={moteBRef} position={[-0.65, -0.18, -0.27]} raycast={noRaycast}>
        <octahedronGeometry args={[0.08, 0]} />
        <meshStandardMaterial
          color="#e8baff"
          emissive="#c58dff"
          emissiveIntensity={1.25}
          toneMapped={false}
        />
      </mesh>
    </group>
  );
};
