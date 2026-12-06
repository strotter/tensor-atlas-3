# WebXR feasibility

**Assessment date:** 2026-12-05  
**Target:** Meta Quest 3 in Meta Quest Browser, using an immersive WebXR session  
**Scope:** Investigation and implementation plan; no runtime changes are included.

## Recommendation

WebXR is a feasible incremental extension for Tensor Atlas. The existing React Three Fiber and Three.js scene can be rendered in stereo by Three.js, and `@react-three/xr` is designed to add XR sessions, controller/hand input, and R3F pointer events to an existing Fiber scene. The current React 19, Fiber 9, and Three 0.174 stack fits the peer dependency range published by the current XR v6 package. There is no need to replace the renderer or data model.

The smallest useful first release is an atlas-only immersive mode for the existing compact synthetic experiment. Keep experiment choice, checkpoint pair, selected tensor, and temporal state in the existing app state. Add an explicit **Enter VR** action, use the headset pose for viewing, allow controller-ray selection of the existing instanced atlas, and show the selected tensor’s exact coordinates and values on a small spatial panel. Preserve the existing desktop view and controls outside XR.

Do not make MLP Planet, full DOM inspector panels, or hand tracking prerequisites for the first headset path. Each can follow once the base session, selection, and frame-time behavior are validated on a physical Quest 3.

## Current architecture

| Area | Existing implementation | XR implication |
| --- | --- | --- |
| App state | [App.tsx](../src/App.tsx) owns the synthetic/recorded source, experiment, A/B checkpoints, α playback, atlas layout, selection, focus, and camera flight requests. | Selection and tensor data can be shared with XR without changing the provider contract. XR-specific camera and UI state should be added alongside this state. |
| Atlas scene | [AtlasScene.tsx](../src/scene/AtlasScene.tsx) creates a Fiber `Canvas`, fog/grid, `CameraRig`, and `AtlasMesh`. It currently uses `OrbitControls`, GSAP camera flights, and a desktop canvas DPR range of 1–2. | Attach the XR session to this canvas and use a different camera/navigation rig while immersed. Desktop orbit and camera flights should continue when XR is inactive. |
| Tensor geometry | [AtlasMesh.tsx](../src/scene/AtlasMesh.tsx) draws the 19,712 exact scalar entries as one `InstancedMesh` of boxes. Endpoint values, temporal statistics, metadata, and two-layout morph data are instance attributes. Guide frames and optional delta vectors are line geometry. | The current atlas already avoids one-object/one-draw-call overhead. XR still processes the instances and shader for each eye, and the current `frustumCulled={false}` prevents visible-region rejection. |
| Atlas shader | [atlas.glsl](../src/scene/atlas.glsl) computes layout morphing, temporal deformation, shading, contours, and selection/hover emphasis in GLSL. | It uses the usual Three.js projection/view matrices, `cameraPosition`, vertex attributes, and `fwidth`; it does not use `gl_FragCoord` or a single-eye screen-space coordinate assumption. Stereo compatibility is likely, subject to device shader validation. |
| UI and inspection | The top bar, experiment chooser, temporal dock, help, command line, hexdump, and tensor-health/outlier panes are HTML/CSS around the canvas. Selection callouts and landmarks use drei `<Html>`. | Ordinary DOM and drei `<Html>` are not a dependable in-world UI in immersive VR. Keep browser controls for pre-entry, then show the selected tensor’s compact values in Three.js geometry/text. Full hexdump and analysis panels can be redesigned as optional spatial panels later. |
| MLP Planet | [MlpPlanetScene.tsx](../src/experiments/mlpPlanet/MlpPlanetScene.tsx) creates a separate Canvas and camera rig. Its 4,096 weighted edges are represented by one GPU-curved line-segment object (8 segments per edge) and 4,096 weight crystals in another instanced mesh, alongside nodes, shells, rings, and procedural shader effects. | It cannot simply be wrapped with the atlas as another XR canvas. A later phase should reuse one XR-enabled Canvas/session and add MLP-specific level of detail; do not include it in the first Quest target. |
| Glimmer | [TensorCompanion.tsx](../src/scene/TensorCompanion.tsx) follows the camera/focus point, reacts to selected or hovered elements, and periodically visits nearby high-interest tensor landmarks. It is non-interactive. | The curiosity logic can become a spatial guide, but its current desktop focus target is OrbitControls’ target. It needs an XR-aware head/focus reference and should not obscure selection or move the user/camera. |
| Deployment | [vite.config.ts](../vite.config.ts) binds Vite to `127.0.0.1` on HTTP. | This is not reachable from a Quest over LAN, and a headset session needs a secure origin. Development and production hosting need an HTTPS path. |

The compact built-in synthetic scene contains 37 named tensors (36 unique arrays and a tied output view) and 19,712 rendered scalar entries. This is a practical first XR dataset. It should not be treated as proof that arbitrary large recorded models will fit the standalone headset.

## Compatibility and risks

### WebXR and `@react-three/xr`

The current app uses React 19, `@react-three/fiber` 9, `@react-three/drei` 10, and Three 0.174. The current `@react-three/xr` v6 package declares peers that include Fiber 8+, React 18+, and Three.js, so the stack is version-compatible at the dependency level. Its documented pattern is to create an XR store, add `<XR>` inside `<Canvas>`, and call `store.enterVR()` from a user action. The store can configure controllers and hands, and the package integrates with Fiber event handlers. Pin a v6 release during implementation and verify against the installed versions rather than relying on a floating `latest` tag.

Meta Quest Browser supports WebXR immersive sessions. Detect `navigator.xr` and `isSessionSupported('immersive-vr')` at runtime; do not infer support from a user-agent string. Session entry must follow a user gesture. If the app is embedded, the embedding Permissions Policy must allow `xr-spatial-tracking`.

### Stereo and shader behavior

Three.js owns the WebXR camera and renders the scene from the left- and right-eye views. The atlas shader’s matrix inputs and instance attributes are a conventional fit for that path. The custom MLP shaders also use standard view/projection matrices and `cameraPosition`, but their procedural noise, transparent layers, and multiple effects make them a higher-cost and higher-risk first target.

The likely compatibility risk is not a need to hand-author left/right projections; it is validating all custom materials on the browser’s WebGL implementation, especially eye-dependent camera uniforms, derivatives used for contour anti-aliasing, and transparent/depth-write behavior. `@react-three/xr` must own the renderer’s XR session. Avoid a second manual renderer loop or side-by-side stereo code.

### Camera, locomotion, and scale

`OrbitControls` and GSAP currently alter a desktop camera position and target. In XR, the headset pose is runtime-controlled; those controls must be disabled while the session is active. Programmatic focus should move the atlas or XR origin through an XR-specific rig rather than overwrite the tracked eye pose.

Atlas coordinates are abstract units: the wall layout’s cell pitch is 0.24 units, with each block board about 35 by 17.5 units. Existing desktop camera presets sit tens of units from the scene. Those positions and dimensions are not comfortable meter-scale VR defaults. Provide an XR starting placement in front of the user and a bounded world-scale control, then tune scale and eye-level placement on-device.

For the first version, support natural room-scale walking plus an explicit recenter action and controller-ray teleport/focus to the chosen tensor or layer. This gives users spatial navigation without requiring continuous artificial movement. A later comfort phase can add thumbstick locomotion and snap turning. Keep world scale separate from head pose and controller transforms.

### Controller and hand interaction

Controller ray selection maps naturally to the existing `onClick`/selection callback and preserves exact tensor indices. Hover can drive the existing highlight/callout state. The initial path should use controllers because they provide a clear ray, trigger, and thumbstick for navigation. Measure the raycast cost: Fiber/Three raycasting against this `InstancedMesh` may examine many instances, and desktop mouse handlers currently run pointer-move raycasts against the whole atlas.

Quest Browser also exposes WebXR hand input, and `@react-three/xr` has hand support. Treat hands as an optional follow-on: use a simple pinch-to-select gesture or the library’s pointer abstraction, provide visible selection feedback, and avoid Meta’s system-reserved palm-pinch gesture. Verify hand tracking in the actual browser/session rather than assuming that the headset’s general hand-tracking setting guarantees the exact WebXR input profile.

### Selection and inspection UI

The experiment and representation can be selected in the existing browser UI before entry. While immersed, expose only the controls needed to use the scene: exit, recenter, world scale, layout/focus navigation, and the selected tensor’s ID, row/column, A/B values, delta, and sign-flip status. The app already derives those values through `pair.getElementView`, so this panel can reflect the current selection without adding another data path.

Keep a full-precision/details route available in a future wrist-anchored or world-anchored panel. Reusing `HexDumpPane` directly is not sufficient because it is a DOM virtualized table. WebXR DOM Overlay is an optional platform feature and should not be a dependency for the basic immersive inspector.

### Glimmer as a spatial companion

Glimmer’s existing data-driven curiosity model is well suited to suggesting places to inspect: it ranks tensor landmarks using energy, coherence, and sign flips, reacts to selection, and never changes model values. A spatial adaptation could move toward a nearby tensor landmark, turn toward it, and point or pulse when the user selects it.

For that adaptation, derive its tether from the XR viewer pose and XR scene root, not the old OrbitControls focus target. Keep Glimmer outside the controller ray-hit path, avoid placing it in the user’s central view, and make its autonomous visits pause during selection, navigation, and layout transitions. Leave it off by default in the first Quest milestone until interaction and frame costs are known.

## Standalone Quest 3 performance

Quest 3 advertises 2,064 × 2,208 pixels per eye and 8 GB of device DRAM. Meta documents a 72 Hz default for WebXR sessions in Quest Browser, which gives roughly **13.9 ms per frame** for CPU and GPU work combined. This is a target, not a Tensor Atlas benchmark; browser, compositor, and OS use part of the device resources, and actual render-target size and available memory must be measured on the target browser build.

The atlas’s packed per-instance attributes are about 128 bytes per element; the instanced raycast matrices add 64 bytes per element. Together that is roughly **3.6 MiB** of instance buffers before base geometry, provider data, cached layouts, temporal analysis, and browser/runtime overhead. This is modest in isolation, but it is not the app’s total memory use. At 19,712 instances, a box draw submits 709,632 indices (36 per box) per eye. Stereo does not make the scene’s work free: each eye has a separate view and can substantially increase vertex and fragment work.

The existing low draw-call count is an advantage: the main atlas is one instanced draw, with guide lines and optional vectors as a small number of additional draws. The bigger risks are shader/fragment cost, the full-screen stereo resolution, transparent overdraw, disabled frustum culling, and CPU-side selection/layout work. The MLP’s curved filaments and crystals are also instanced/batched, but it adds 32,768 line segments and 4,096 crystals plus procedural, transparent materials and more per-frame updates.

Recommended adaptive strategy:

1. **Start with the current compact atlas and measure it.** In XR, default to the wall layout, hide optional delta vectors and landmark labels, cap the XR render scale where supported, and leave temporal playback paused until requested.
2. **Use visible-region and distance budgets if profiling calls for them.** At a distance, show tensor/layer summaries; near a tensor, reveal element-level instances and exact picking. Add frustum/spatial-bucket filtering rather than sending every instance through the shader when only a small region is visible. Preserve the same tensor IDs and values behind each level of detail.
3. **Keep instancing and bound extra geometry.** Keep one atlas instance draw where possible; budget labels, leader lines, Glimmer parts, and vectors. For MLP Planet, select a top-K or neighborhood subset of 4,096 edges at distant/overview levels, then expand connections and scalar crystals on approach.
4. **Use measured quality settings.** Provide an XR quality tier that can reduce render scale, contour work, animation frequency, and transparency before reducing data fidelity. Use runtime-supported foveation/frame-rate options only after confirming Quest Browser support. Do not assume desktop `dpr={[1, 2]}` is an appropriate headset setting.
5. **Profile on device.** Use Quest Browser remote DevTools for CPU traces and Meta’s GPU profiling tools for vertex/fragment cost. Desktop emulation is useful for session and interaction logic, but cannot validate standalone GPU performance or comfort.

There is no reason to begin by replacing the current instanced atlas with a different renderer. First measure the compact scene at the browser’s 72 Hz target; then introduce an XR quality tier and visible-region LOD only where the trace shows a bottleneck.

## HTTPS and deployment

Immersive WebXR requires a secure context and a user-initiated session request. Production needs HTTPS and same-origin (or correctly CORS-configured) API access. The current Vite server binds only to loopback HTTP, so a Quest on the LAN cannot open it. For headset development, either bind a LAN-reachable address and serve HTTPS with an accepted certificate, or use USB/ADB port forwarding and open the forwarded `localhost` URL (localhost is treated as a secure context). If deployed in an iframe, allow `xr-spatial-tracking` in the Permissions Policy.

The UI should show **Enter VR** only after feature detection succeeds and provide a clear unavailable/error state otherwise. Add the session request directly to the click handler so it retains the browser’s required transient user activation.

## Smallest incremental implementation

Target the current default synthetic `training-sequence` experiment and atlas representation first:

1. Add a pinned `@react-three/xr` v6 dependency and a single XR store. Wrap the atlas scene in `<XR>` within its existing `Canvas`; start only `immersive-vr`.
2. Add a feature-detected **Enter VR** control to the existing app shell. Keep experiment selection and all app-level tensor state as-is; the desktop path remains the default when no XR session is active.
3. Add an XR camera/navigation path that disables OrbitControls and camera tweens during the session. Place the existing atlas comfortably in front of the user, support head movement and room-scale walking, and add recenter plus a bounded scale/teleport control.
4. Route controller pointer/click events on atlas instances into the existing selection callbacks. Show a compact, actual 3D selected-tensor panel using `getElementView`; do not rely on DOM callouts for the immersive readout.
5. Keep playback, dataset changes, MLP Planet, Glimmer, and the detailed HTML panes available on desktop. Add only one XR panel and test controller selection, exit/re-entry, and selection-state continuity on Quest 3.

This milestone meets the user goal: enter an existing synthetic experiment, look and move around its geometry, select a scalar, and inspect its tensor identity and numeric values.

## Phased implementation plan

| Phase | Deliverable | Exit criteria |
| --- | --- | --- |
| 0. Session shell | XR dependency/store, runtime capability check, explicit Enter/Exit action, secure test URL. | Quest Browser starts and ends `immersive-vr`; desktop still starts normally. |
| 1. Atlas inspection MVP | Existing compact synthetic atlas in XR, tracked headset view, controller ray selection, 3D selected-value panel, recenter and simple world-scale/teleport navigation. | A user can select a tensor entry, read its exact tensor ID/coordinates/A/B/Δ, and continue using the desktop UI after exit. No regressions to established desktop controls. |
| 2. Comfort and input | Teleport/focus improvements, snap turning or optional thumbstick locomotion, hand tracking as an optional input path, XR-specific control panel. | Controls remain discoverable and comfortable; hand support fails gracefully when unavailable. |
| 3. Adaptive rendering and companion | Profile-driven quality tiers, visible-region/near-field LOD, optimized picking, Glimmer’s spatial guide behavior. | Maintain the selected browser frame-time target on physical Quest 3 under representative use; exact data remains inspectable at close range. |
| 4. MLP Planet and larger models | Reuse one XR session/canvas, add MLP edge/node LOD and large-model spatial budgets; offer a PC-connected profile. | Planet and larger datasets have measured standalone budgets, with PC WebXR/OpenXR as the higher-headroom option where a compatible PC browser/runtime is available. |

PC-connected VR is a useful alternative when the user needs larger or denser visualizations: Quest Link/Air Link can connect the headset to a VR-capable PC, and a compatible desktop WebXR browser can render against an OpenXR runtime. This shifts graphics work to the PC but adds a supported-browser/runtime and connection setup requirement. It does not remove the need for data-level aggregation, because the current app’s built-in experiment is intentionally compact and large-model ingestion/inspection has its own limits.

## References

- [Meta VR Browser overview](https://developers.meta.com/vr/documentation/web/) — Meta Quest Browser supports hosted web and immersive WebXR experiences.
- [Meta browser specifications](https://developers.meta.com/vr/documentation/web/browser-specs/) — runtime feature detection guidance and Quest Browser test/debug information.
- [Meta WebXR First Steps React](https://developers.meta.com/vr/documentation/web/web-sample-webxr-first-steps-react/) — current React Three Fiber / React Three XR example with controller input.
- [@react-three/xr repository and docs](https://github.com/pmndrs/xr) — store, `<XR>`, controller/hand configuration, and Fiber event integration; [XR store tutorial](https://pmndrs.github.io/xr/docs/tutorials/store).
- [Meta WebXR Hands](https://developers.meta.com/vr/documentation/web/webxr-hands/) — WebXR hand tracking support and gesture notes for Meta Quest Browser.
- [MDN WebXR permissions and security](https://developer.mozilla.org/en-US/docs/Web/API/WebXR_Device_API/Permissions_and_security) — secure context, user intent, and `xr-spatial-tracking` Permissions Policy requirements.
- [Meta WebXR frame-rate control](https://developers.meta.com/vr/documentation/web/webxr-frames/) — Quest Browser’s default 72 Hz WebXR session rate and frame-rate API notes.
- [Meta WebXR performance workflow](https://developers.meta.com/vr/documentation/web/webxr-perf-workflow/), [best practices](https://developers.meta.com/vr/documentation/web/webxr-perf-bp/), and [profiling tools](https://developers.meta.com/vr/documentation/web/webxr-perf-tools/) — frame budgets, overdraw/fill-rate guidance, and headset profiling.
- [Meta Quest 3 specifications](https://www.meta.com/quest/quest-3/) — advertised per-eye display resolution, refresh modes, and device DRAM.
- [Meta Quest Link improvements](https://developers.meta.com/vr/blog/meta-quest-link-improvements/) — Quest Link/PCVR capability context.
