# MLP Planet cinematic capture

The cinematic mode is a lightweight capture layer around the existing MLP Planet scene. It uses the existing Celestial Atlas preset, altitude stops, GSAP camera flights, checkpoint interpolation, and planetary shaders. The computational snapshot and spatial mapping are unchanged.

## Enter capture mode

1. Start Tensor Atlas with `npm run dev` and select **MLP Planet**.
2. Click **CINEMA** in the planet HUD. Capture mode selects **Celestial Atlas**, Block 0, and the Universe composition.
3. Use the capture panel to choose a reference shot, set checkpoint alpha, and adjust animation rate. The camera approach slider moves along the repeatable Universe → Core path; alpha and shader animation have separate controls.
4. Choose **FULLSCREEN** for browser fullscreen. Press **H** to hide or show the capture panel. The hidden-panel view removes the workbench UI, scene labels, landmark pins, hover callouts, and cursor. Press **Escape** to leave capture mode.

The initial timing is **8 seconds per shot at 120 BPM**, or 16 beats. The shot-duration value sets the duration of an altitude flight and a complete alpha A→B or B→A sweep. BPM is saved as shot timing metadata and the panel displays the beats per shot. Animation rate controls the shader and scene animation clock separately from approach and alpha.

## Repeatable camera paths

The four altitude references reuse `ALTITUDE_STOPS` from the planetary scene:

| Reference | Scene | Framing |
| --- | --- | --- |
| Universe | surrounding tensor bodies and planet silhouette | wide establishing view |
| Atmosphere | cyan entry halo and planet crust | approach view |
| Mantle | revealed 32→64→32 shells and synaptic filaments | computational topology |
| Core | scalar weight crystals | close detail |

**PLAY DESCENT** flies Universe → Atmosphere → Mantle → Core. **PLAY RETURN** flies the same positions in reverse. Each leg uses the configured shot duration and the existing smooth camera flight and continuous planetary transition. Individual shot buttons use the same fixed positions and can be repeated for matching references.

The additional shots are:

- **Synaptic highways:** a mantle composition of the existing directed filaments.
- **Weight crystal:** the core composition with the highest activation-relevance scalar connection selected, so its existing crystal and connected route receive the scene's focus treatment.
- **Glimmer:** a close portrait of an optional small faceted companion with its wire shell, luminous core, orbital ring, and two motes. It is only added when Glimmer is enabled; the model weights, connections, and spatial mapping are not changed.

## Save reference frames

Select **1920 × 1080** or **3840 × 2160**, then click **SAVE PNG**. The export renders only the live 3D canvas at the requested 16:9 dimensions; HTML controls and labels are not part of the image. Filenames include Block, shot, alpha, resolution, and capture time.

Suggested Celestial Atlas reference set:

1. **Universe**, alpha `0.00` or `0.50`: show the neighboring tensor bodies and the planet against the starfield.
2. **Atmosphere**, alpha `0.50`: preserve the atmospheric entry halo and data-driven crust.
3. **Mantle**, alpha `0.50`: keep the three computational strata and synaptic highways visible.
4. **Core**, alpha `1.00`: capture the selected weight crystal at the endpoint.
5. **Synaptic highways**, alpha `0.50`: capture the directed filament network at mantle scale.
6. **Weight crystal**, alpha `0.50` or `1.00`: capture the focused scalar and its route.
7. **Glimmer**, alpha `0.50`: enable Glimmer and capture its close planetary portrait.

Use one alpha value consistently when you want endpoint references to match. For visual change between checkpoints, use the same A/B pair and record the selected alpha with the output. The default fixture is synthetic; the MLP Planet visualizes its defined local probe over checkpoint embedding rows, not a full tokenized model forward pass. Keep that source description with any Higgsfield prompt or published footage.

## Record animated footage

The capture panel's **RECORD 60 FPS** button records the scene canvas with `HTMLCanvasElement.captureStream(60)` and the browser `MediaRecorder`, at the selected 1080p or 4K size. The output is a silent WebM and excludes the HTML controls. Start recording before starting a camera path; stop after the desired endpoint. At 4K, confirm the GPU can maintain the desired render rate before a long take.

Canvas capture is real-time, so the browser may miss samples when rendering is slower than 60 FPS. The requested stream rate is a capture target, not an offline frame-by-frame guarantee. For a constant-frame-rate MP4 suitable for editing or upload, convert the WebM with FFmpeg:

```sh
ffmpeg -i input.webm -vf "fps=60" -r 60 -c:v libx264 -crf 16 -preset slow -pix_fmt yuv420p output-cfr.mp4
```

The browser capture route is the shortest in-app workflow. An external recorder such as OBS can also write a fixed 60 FPS output; it may repeat frames if the scene renders more slowly, so it does not restore motion that was missed. The web platform's canvas stream and recording APIs are documented by [MDN: `HTMLCanvasElement.captureStream()`](https://developer.mozilla.org/en-US/docs/Web/API/HTMLCanvasElement/captureStream) and [MDN: MediaStream Recording API](https://developer.mozilla.org/en-US/docs/Web/API/MediaStream_Recording_API).

## Creative direction and provenance

Concept 5 in [speculative-music-videos.md](./speculative-music-videos.md) guides the cosmic descent from planet silhouette to an individual scalar crystal. Concept 7's return-to-origin edit suggests using the reverse path as a visual resolution while keeping the planetary scene's own topology intact. Concept 10 informs Glimmer's consistent small scale and restrained companion design.

For each exported set, keep the experiment/source, Block, checkpoint A/B, alpha, probe selection, Celestial Atlas preset, resolution, shot duration, BPM, and animation rate with the capture notes. Use the same checkpoints and probe when matching reference frames across a generated sequence.
