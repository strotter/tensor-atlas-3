# Tensor Atlas

### Put your camera inside a transformer.

A checkpoint is usually a collection of arrays tucked away in a file. Tensor Atlas gives those numbers a place to live.

Each scalar parameter becomes a selectable piece of geometry. Choose two checkpoints and the difference between them becomes height, color, and motion. Orbit the model, change its shape, scrub through time, and follow a striking update back to its tensor name and exact row and column.

It is a small research instrument for looking closely at a big idea: **what does it mean for a model to change?**

> Drag through an architecture. Scrub from A to B. Watch the weights move.

## The first landscape

The built-in scene is an intentionally compact arithmetic-motif transformer: **2 blocks, 2 attention heads, width 32, and an MLP width of 64**. Its catalog contains 37 named tensors: 36 unique parameter arrays plus an output matrix tied to the token embedding. The atlas renders 19,712 scalar entries, including that tied view.

The default source is **synthetic**. Its seeded 301-checkpoint trajectory (steps 0–3000, stride 10) is designed to make training-like patterns inspectable: warmup, attention specialization, sign reversals, MLP consolidation, and late drift. All built-in checkpoints are generated research fixtures; an actual training run must come through the recorded source.

The app also has a **recorded** source mode for actual checkpoint artifacts. This repository contains the client and its adapter contract; the service and recorded weights live outside it. The setup notes below explain the boundary.

An earlier `SyntheticCheckpointProvider` remains exported from the data module. It generates illustrative weights for a Qwen3-0.6B-shaped architecture; the current app screen uses the compact two-block temporal catalog described here.

## Take a guided flight

1. Start with the **wall** layout. Tensor rows and columns stay neighbors; attention heads have visible seams, and MLP neurons line up between the input and output matrices.
2. Choose **sign-flip** and **sign-crossing**. Scrub α from 0 to 1 and watch parameters cross zero; the color and relief call out where and when polarity changes.
3. Switch to **phase-scatter**. Each point is placed by its starting value, signed change, and spatial coherence. A coherent wave and an isolated spike now occupy different regions of the same mathematical space.
4. Select a point. Its tensor coordinate, endpoint values, delta, and floating-point representation are available for inspection. The outlier view can fly you directly to the largest changes.
5. Turn on **Glimmer**. Give the little tensor spirit a moment: it follows your camera, notices what you select, and sometimes wanders over to a nearby change that looks interesting.

Mouse drag orbits the scene; the wheel zooms. Press `:` to open the command line, or press `?` for the in-app help.

## A tensor is a place

The same parameter data can be read through several spatial arrangements. Each layout encodes a different relationship:

| Layout | What the space emphasizes |
| --- | --- |
| `wall` | A matrix-faithful architectural blueprint: embeddings, attention, MLP, and output sit in model order. |
| `spine` | Blocks stack as an explorable backbone; expand a block to inspect its sub-tensors. |
| `curtain` | The architecture hangs around a curved gallery, turning parameter sheets into a walk-through. |
| `torus` | Components become concentric shells: normalization inside, attention in the middle, MLP outside. |
| `scatter` | A phase-space view: **X = State A**, **Y = B − A**, **Z = neighborhood coherence**. The zero-change plane is explicit. |

These are intentional mathematical projections. In the wall, tensor identity and matrix coordinates determine where each value goes. In scatter, the axes answer a different question: how does a value change, and how does that change relate to its neighbors?

### Time has a shape

The temporal dock treats two checkpoints as endpoints, **A** and **B**. Its α control interpolates between their values while the GPU shader updates the scene. Color encodings expose signed change, state, zero crossings, spatial coherence, or relative tensor energy. Geometry can show state relief, signed delta above and below a zero datum, or the interpolated state as terrain.

Behind each view, the temporal analysis computes element-level deltas, sign flips and crossing times, local coherence, tensor energy, and change summaries. Selecting a surface element keeps the visualization tied to a concrete tensor coordinate. Color patterns are cues for inspection; behavioral interpretation still depends on the values and model context.

### The MLP becomes a small planet

The **MLP Planet** is a separate, explicitly experimental representation. It takes one block's `32 → 64 → 32` feed-forward network and renders its 64 GELU neurons, 4,096 weighted connections, channel structure, and surrounding transformer components as a navigable planetary system.

Its geometry is connected to computation. At the current α, the app interpolates checkpoint parameters and evaluates a local MLP probe:

```text
token embedding + position embedding
        → LayerNorm
        → W₀ · x + b₀
        → GELU
        → W₂ · h + b₂
```

Choose an ensemble over the model's 32 vocabulary rows or inspect one row at a time. The planet can emphasize activation flow, weight coupling, or temporal change. Functional-affinity placement uses the incoming and outgoing weight patterns to organize channels and neurons; changing altitude takes you from the surrounding tensor universe to shells, connections, and individual weight crystals.

This is a local probe of the block's MLP using the checkpoint's own embedding vectors. Vocabulary row indices stand in for tokens; text tokenization and attention-context activations are outside this computation. The visual question stays precise: how do these weights route this defined probe?

### Meet Glimmer

Glimmer is a tiny floating companion sharing the atlas with you. It cannot be selected or interfere with tensor picking, and it never changes the data. It tethers itself near the camera, looks toward a hovered or selected parameter, and glows according to the local change: warm for positive movement, cool for negative, bright pink for a sign flip.

When you leave it alone, Glimmer sometimes explores nearby tensor landmarks. Its curiosity is grounded in the scene: changed tensors with more energy, sign flips, or coherent updates are more likely to attract a visit. It pauses this wandering during layout morphs and respects the system's reduced-motion preference. On an identical-checkpoint view, where nothing changes, its glow quiets down too.

There is something delightfully odd about having a little creature accompany you through matrices. There is also a useful idea hiding in the oddness: the model's change statistics can become a gentle guide to what might be worth inspecting next.

## Experiments already in the atlas

The synthetic experiment selector reuses the same parameter catalog to isolate controlled visual cases:

| Experiment | What to look for |
| --- | --- |
| `training-sequence` | A deterministic 301-checkpoint trajectory with warmup, attention motifs, MLP consolidation, and annealing phases. Choose any A → B pair. |
| `uniform-shift` | Clean positive and negative tensor-wide changes. |
| `localized-patch` | A few sharply changing matrix regions surrounded by a quiet field. |
| `sign-reversals` | Polarity changes and their zero-crossing moments, alongside same-sign growth. |
| `sparse-spikes` | Rare, large updates against mostly unchanged parameters. |
| `distributed-drift` | Small changes across nearly every parameter. |
| `coherent-patterns` | Structured waves and neuron strips beside an equal-scale noisy control. |
| `identical-null` | A zero-change control for checking that the visual language settles to stillness. |

These cases help answer practical research questions: can a sparse event be distinguished from a coherent update? Does the zero-change case remain visually honest? Which patterns survive when the same data is rearranged?

## Run it locally

You will need Node.js 18 or newer and npm, plus a desktop browser with WebGL support.

```bash
git clone https://github.com/strotter/tensor-atlas-3.git
cd tensor-atlas-3
npm install
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The dev server binds to that address and port.

To make a production bundle:

```bash
npm run build
npm run preview
```

### Commands worth trying

Type these into the command line opened with `:`:

```text
:exp sign-reversals
:shade sign-crossing
:layout scatter
:step 400 1600
:glimmer on
:planet B0 mantle
```

`1`–`5` switch atlas layouts, `6` opens MLP Planet, `Space` plays A → B, `Shift+Space` plays in reverse, and `a` / `b` jump to the endpoints. Press `?` for the complete command and shortcut list.

### Recorded checkpoints

The recorded source calls `GET /api/meta` and `GET /api/tensor?kind=parameter&name=…&step=…`. The metadata endpoint must provide the ordered checkpoint steps, the matching 37-entry tensor catalog, and training loss. Tensor requests return binary float32 values with an `X-Tensor-Meta` header. The client validates shapes, axes, names, and values before committing a pair to the scene.

Vite proxies `/api` to `http://127.0.0.1:8000` by default. Point it at an adapter with:

```bash
VITE_ARTIFACT_API_TARGET=http://127.0.0.1:8000 npm run dev
```

The adapter service, training run, and recorded weights are external dependencies. A compatible service enables recorded mode; the synthetic source is available and fully interactive out of the box.

## Under the hood

Tensor Atlas is a React + TypeScript app rendered with React Three Fiber and Three.js. The atlas packs per-element endpoint values and temporal statistics into instanced geometry attributes; a custom GLSL shader controls interpolation, relief, shading, highlighting, and layout morphs. The scrubber updates a shader uniform directly so continuous movement does not depend on a React render for every frame.

The code is organized around the research surface:

- `src/data/` defines tensor catalogs, synthetic experiments, recorded-checkpoint ingestion, numeric formats, and temporal analysis.
- `src/scene/` builds the atlas layouts, GPU mesh and shader, camera navigation, and Glimmer.
- `src/experiments/mlpPlanet/` computes the MLP probe, functional channel placements, planetary geometry, and its independent visual controls.
- `src/ui/` contains the temporal dock, command line, tensor/bit inspector, shader source viewer, and outlier and health panels.
- `src/App.tsx` connects the data source, representations, transport, selection, and controls.

The repository history shows the project growing in layers: an initial weight atlas, temporal shader and analysis work, recorded-checkpoint integration, the isolated MLP Planet experiment, then Glimmer and its integration into the main scene. The `experiments/temporal-shaders`, `experiments/checkpoint-integration`, `experiments/glimmer`, and `experiments/planetary-glimmer` refs preserve stages of that work; `main` brings them together while keeping the planetary representation distinct from the core atlas.

## Screenshots

There are no checked-in screenshots yet. To capture a useful first pair, run the app locally, set the browser to a wide desktop viewport (around 1600 × 1000), then:

1. For the atlas, enter `:exp sign-reversals`, `:shade sign-crossing`, and `:glimmer on`. Keep the wall layout and frame the full model with enough room to see the temporal dock and legend.
2. For the MLP, enter `:planet B0 mantle` and capture the neuron shells, connection paths, and visual transition lab controls. A second close view at `:planet B0 core` makes the scalar-level detail legible.

Use the browser or operating system's screenshot tool and save the images under a repository asset path such as `docs/images/`; then embed them here with relative Markdown links. The scene is animated, so pause the scrubber and wait for Glimmer to settle into a clear pose before capturing.

## A note on interpretation

The atlas is an instrument for exploration. Its spatial encodings preserve named tensor identity and expose exact numeric relationships, while its more expressive layouts and planetary metaphors help reveal patterns to investigate. A compelling shape is a lead to follow back to its values, coordinates, and context.
