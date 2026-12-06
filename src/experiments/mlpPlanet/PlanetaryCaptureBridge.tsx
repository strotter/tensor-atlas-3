import React, { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { useThree } from '@react-three/fiber';

export type CaptureWidth = 1920 | 3840;
export type CaptureFrameHandler = (width: CaptureWidth, fileName: string) => Promise<void>;

export interface PlanetaryCaptureBridge {
  captureFrame: CaptureFrameHandler;
  startRecording: (width: CaptureWidth, fps: 30 | 60, fileName: string) => Promise<void>;
  stopRecording: () => void;
}

interface PlanetaryCaptureBridgeProps {
  onReady: (bridge: PlanetaryCaptureBridge) => void;
}

function downloadBlob(blob: Blob, fileName: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = fileName;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Exports the live R3F scene at 16:9 without capturing any HTML controls. */
export const PlanetaryCaptureBridgeNode: React.FC<PlanetaryCaptureBridgeProps> = ({ onReady }) => {
  const { gl, scene, camera, size } = useThree();
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const restoreSizeRef = useRef<(() => void) | null>(null);

  const resizeForCapture = (width: CaptureWidth) => {
    const previousAspect = camera instanceof THREE.PerspectiveCamera ? camera.aspect : null;
    const previousPixelRatio = gl.getPixelRatio();
    const restore = () => {
      gl.setPixelRatio(previousPixelRatio);
      gl.setSize(size.width, size.height, false);
      if (camera instanceof THREE.PerspectiveCamera && previousAspect !== null) {
        camera.aspect = previousAspect;
        camera.updateProjectionMatrix();
      }
      gl.render(scene, camera);
    };
    try {
      gl.setPixelRatio(1);
      gl.setSize(width, Math.round((width * 9) / 16), false);
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.aspect = 16 / 9;
        camera.updateProjectionMatrix();
      }
      gl.render(scene, camera);
      return restore;
    } catch (error) {
      restore();
      throw error;
    }
  };

  const bridge = useMemo<PlanetaryCaptureBridge>(
    () => ({
      captureFrame: async (width, fileName) => {
        if (recorderRef.current) throw new Error('Stop the active recording before saving a frame.');
        const restore = resizeForCapture(width);
        try {
          const blob = await new Promise<Blob>((resolve, reject) => {
            gl.domElement.toBlob((result) => {
              if (result) resolve(result);
              else reject(new Error('The browser could not encode the PNG frame.'));
            }, 'image/png');
          });
          downloadBlob(blob, fileName);
        } finally {
          restore();
        }
      },
      startRecording: async (width, fps, fileName) => {
        if (recorderRef.current) throw new Error('A recording is already in progress.');
        if (typeof gl.domElement.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
          throw new Error('Canvas recording is not supported by this browser.');
        }
        restoreSizeRef.current = resizeForCapture(width);
        let stream: MediaStream | null = null;
        try {
          stream = gl.domElement.captureStream(fps);
          chunksRef.current = [];

          const mimeType = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8'].find((type) =>
            MediaRecorder.isTypeSupported(type)
          );
          if (!mimeType) throw new Error('This browser does not support VP8 or VP9 WebM recording.');
          const options: MediaRecorderOptions = {
            videoBitsPerSecond: width === 3840 ? 32_000_000 : 16_000_000,
            mimeType,
          };
          const recorder = new MediaRecorder(stream, options);
          recorderRef.current = recorder;
          recorder.ondataavailable = (event) => {
            if (event.data.size > 0) chunksRef.current.push(event.data);
          };
          recorder.onstop = () => {
            const blob = new Blob(chunksRef.current, { type: recorder.mimeType || 'video/webm' });
            stream?.getTracks().forEach((track) => track.stop());
            recorderRef.current = null;
            chunksRef.current = [];
            restoreSizeRef.current?.();
            restoreSizeRef.current = null;
            if (blob.size > 0) downloadBlob(blob, fileName);
          };
          recorder.start(1000);
        } catch (error) {
          stream?.getTracks().forEach((track) => track.stop());
          recorderRef.current = null;
          restoreSizeRef.current?.();
          restoreSizeRef.current = null;
          throw error;
        }
      },
      stopRecording: () => {
        const recorder = recorderRef.current;
        if (recorder && recorder.state !== 'inactive') recorder.stop();
      },
    }),
    [camera, gl, scene, size.height, size.width]
  );

  useEffect(() => {
    onReady(bridge);
  }, [bridge, onReady]);

  useEffect(
    () => () => {
      if (recorderRef.current && recorderRef.current.state !== 'inactive') recorderRef.current.stop();
      else restoreSizeRef.current?.();
    },
    []
  );

  return null;
};
