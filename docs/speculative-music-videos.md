# Tensor Atlas: speculative music video directions

**A creative direction brief for short AI-generated cinematic sequences**

Tensor Atlas starts from a useful fiction: a transformer is not a stack of arrays but a place with distance, weather, gravity, and time. Its parameters can form terrain; updates can behave like migrating light; activation can become a current moving through a small planetary system. These ten video concepts treat that fiction as a world with consistent physical rules. They are designed for image-to-video workflows such as Higgsfield, where a captured atlas frame can anchor each short generated shot.

The concepts range from almost documentary mathematical imagery to intimate character storytelling, industrial science fiction, dream pop, and psychedelic abstraction. Glimmer appears as a recurring traveler: a small faceted, luminous companion with a thin orbital ring, two tiny motes, and a glow that responds to the local change field.

## Source material and visual rules

The current default scene is a compact, synthetic arithmetic-motif transformer: two blocks, two attention heads, width 32, MLP width 64, and 19,712 rendered scalar entries (including the tied output view). The seeded 301-checkpoint trajectory is a research fixture, not a captured training run. It has designed phases for warmup, attention specialization, sign reversals, MLP consolidation, and late drift. The app can also read recorded checkpoints through an external adapter, but recorded weights are not included in this repository. A video should be identified as a visualization of recorded model data only when that source was actually used.

Useful native visual laws:

- **Wall:** matrix neighbors remain neighbors; attention heads have a seam; MLP input and output features line up. The full transformer reads as a vast, low architectural plain.
- **Spine:** embeddings, blocks, and output stack vertically. Expanding a block fans attention, normalization, and MLP tensors into radial islands.
- **Curtain:** tensor sheets hang around a curved, 210-degree gallery. Signed relief billows inward and coherent change can shimmer as a wave.
- **Torus:** normalization occupies an inner ring, attention a middle ring, MLP an outer ring; blocks occupy arcs and embeddings/output form polar halos.
- **Phase scatter:** X is the starting parameter value, Y is signed change, Z is neighborhood coherence. Unchanged values lie on the zero-change plane; isolated spikes and coherent waves separate in depth.
- **Temporal shader:** the scrubber interpolates A→B. Signed change reads as cyan versus amber, polarity reversals flare magenta, coherence separates jade/gold ribbons from coral spikes, and tensor-energy mode grades quiet indigo through violet and orange to gold.
- **MLP Planet:** a navigable 32→64→32 system of input channels, 64 GELU neurons, 4,096 directed connections, and output channels. Concentric shells, a bipolar axis, or nested helices reveal different relationships. Its celestial palette uses deep blue-black, cyan, and amber; thermal forge uses obsidian, orange, and crimson; spectral glass uses green-cyan and cool blue.
- **Glimmer:** a small faceted spirit with a wireframe shell, glowing core, ring, and two motes. Its light turns amber for positive change, cyan for negative, pink for a sign flip, jade for high coherence, and muted blue-green when the pair is unchanged. It follows the camera and looks toward a selected or interesting tensor; it does not move the camera.

The MLP Planet evaluates a local MLP probe using the checkpoint's embedding vectors, optionally as an ensemble over 32 vocabulary rows. Its activation currents and edge relevance are real outputs of that defined probe, not full-model text activations: the app does not run tokenization or attention-context inference for the planet. Use recorded mode when a concept needs evolution from an actual trained checkpoint; use the built-in synthetic experiments for controlled visual studies, and identify them as synthetic.

## Image-to-video workflow

There are no checked-in Tensor Atlas screenshots yet. For each concept below, the reference recipe identifies a reproducible app state to capture. Use a clean 16:9 or wider scene frame, pause the temporal scrubber at a deliberate alpha, and keep one screenshot per visual regime. If the generator accepts multiple references, give it the establishing frame and the intended endpoint frame; otherwise use one reference per clip. Hide UI overlays where possible, but retain a small amount of geometry that makes the layout legible. The prompts ask the model to preserve the source topology and create only plausible camera travel, light, particles, and scale cues. Avoid asking the video model to invent readable tensor names, equations, or labels; add titles and data captions in editorial finishing.

Each clip prompt is intended for a roughly 4–8 second generation. Treat the listed sequences as an edit plan, not a request for a single long generation. Keep a shared seed, subject description, and grade across a concept's clips where the platform supports them.

---

## 1. The Zero Crossing

**Artistic premise.** A scalar changes its mind. The camera enters one parameter's neighborhood and watches a polarity reversal become a passage through a thin, luminous zero surface. The event is presented as a small, exact piece of mathematical theater.

**Music.** Neo-classical chamber music, about **72 BPM**. A single piano note and bowed harmonics establish the value at A; a low string pulse marks the scrub; rising glass harmonics arrive at the crossing; a restrained ensemble resolves at B. Emotion: curiosity → suspended uncertainty → release.

**Visual narrative and environment.** Begin on the matrix-faithful wall as an immense black-blue floor of small parameter tiles. One patch lifts into relief. Magenta beacons mark elements whose values cross zero; the surrounding unchanged field remains quiet and transparent. At the crossing, the camera passes through a narrow translucent plane, then pulls back to reveal that the event belongs to a specific attention-head band rather than a random flash in space.

**Shot sequence and camera.**

1. A slow, high oblique establishing glide over the wall; long-lens compression makes the tile field feel like a measurable landscape.
2. A controlled dolly toward one sign-flipping patch; switch to a macro-like close view with shallow depth of field as the zero-crossing beacons wake in order.
3. Pass through the zero plane on the sustained note, then crane back to the whole head seam as the final chord lands.

Use a simulated 85 mm for the establishing view and a 90 mm macro character for the crossing. Light with a narrow cyan edge and warm amber key; reserve saturated pink-violet for actual reversal points. Grade deep navy with lifted detail in highlights and restrained bloom, close to the atlas's dark background and sign-crossing palette.

**Clip prompts.**

- **Establish:** “Use the reference as a precise matrix landscape: preserve every rectangular parameter tile, its spacing, and the visible head boundary. Slow elevated dolly across a dark blue-black surface with subtle signed relief, cool cyan edge light and tiny amber glints. Scientific, quiet, physically grounded, no labels or extra structures.”
- **Crossing:** “Continue the same tensor patch and geometry from the reference. Make a measured macro push-in as a few magenta-violet points illuminate and a thin translucent zero plane becomes visible between raised and recessed values. Let the glow travel only across the existing patch, not across the entire scene. Shallow focus, no invented symbols.”
- **Resolve:** “From the same zero-crossing landmark, drift backward through the faint plane and reveal the full attention head as a structured matrix field. Magenta beacons dim into cyan and amber endpoint light; hold on the exact existing layout. Gentle crane back, one clean musical release, no geometry morph.”

**Reference frames.** Capture `:exp sign-reversals`, `:shade sign-crossing`, `:deform bipolar-delta`, wall layout; one frame near the scrub's midpoint and one at B. Include the head seam and a visibly quiet surrounding field. A selected flip coordinate makes the close-up target repeatable.

**Musical edit and data.** Cut from wide to patch on the first downbeat, land the camera at the measured crossing time (t_0), then reveal B on the cadence. The scene's `crossingT` values can drive beacon order or editorial timing; A→B values provide actual interpolation. The motif in the supplied synthetic `sign-reversals` fixture is deliberately constructed. Use recorded checkpoints if the video is presented as a real model event.

---

## 2. Head 1: A Ghost in the Circuit

**Artistic premise.** An attention head remembers a pattern, loses it, and reorganizes around its inverse. The head becomes an abandoned transit terminal where a once-bright signal changes direction.

**Music.** Noir trip-hop, **88 BPM**. Dusty kick and tape hiss under a two-note bass figure; the second section adds a reversed snare and a wavering vocal texture; the last hook opens into a wider, cleaner chord. Emotion: suspicion → ache → acceptance.

**Visual narrative and environment.** In the wall layout, head bands become long, tiled viaducts. In sign-crossing shade, same-sign growth stays subdued while reversal regions glow crimson or violet over X-ray-like glass. A cyan line traces the old route; when the values cross, the line fragments and re-forms in the opposite direction. Glimmer follows at a distance, its ring catching the pink sign-flip light.

**Shot sequence and camera.** Open with a low tracking move along one head band, like rails in a foggy station. At the first verse-to-hook change, orbit around the patch so the old route becomes a reversed diagonal. Close on Glimmer's reflected pink core, then pull through an opening to reveal the paired Q/K/V/O projection regions.

Use 35 mm anamorphic character with soft horizontal flares, slow lateral tracking, and one deliberate 180-degree orbit at the reversal. Practical sodium amber pools contrast with cyan fog and crimson-violet fault light. Grain, gentle halation, and slightly lifted blacks create the memory-like grade.

**Clip prompts.**

- **Old route:** “Reference the existing attention matrix as a tiled transit viaduct in deep blue fog. Track low and slowly beside its established diagonal bands. Dim cyan traces travel along the surface, with a few warm amber lamps and realistic haze. Keep the rectangular grid and head seam exact; no rail tracks or signs added.”
- **Reorganization:** “Continue the same matrix and camera height. Make one slow orbit around the highlighted head patch while its magenta-violet crossing points brighten and a cyan diagonal route fades into a new reversed pattern. The transformation should follow the existing pixels and remain localized. Noir trip-hop mood, restrained lens flare.”
- **Glimmer:** “Use the same dark tensor station. The small faceted Glimmer companion from the reference drifts beside the sign-flipping patch, ring rotating gently, pink glow reflected on nearby tiles. Pull back to show adjacent attention projections as separate quiet bands. Maintain the companion's exact shape and scale; no text.”

**Reference frames.** `:exp sign-reversals`, `:shade sign-crossing`, wall. Capture B0's V/O projections and a view where Glimmer sits near the sign reversal. For a broader last shot, capture `:layout spine` with Block 0 expanded to show its attention islands.

**Musical edit and data.** Let the bass loop mark each camera pass; cut the reorganization at the section change, and use the kick on each sign-crossing flash. The seeded training sequence also contains an attention-specialization interval around steps 400→1200, but its head motifs are synthetic. The exact sign changes, tensor identity, and interpolation can still drive the visual event; do not imply attention probabilities or full token-to-token routing are being visualized here.

---

## 3. The Coherence Cathedral

**Artistic premise.** A coherent update is a congregation: many neighboring values move together, and their shared direction becomes visible as a traveling wave.

**Music.** Post-rock, **104 BPM**, broadening from a clean guitar ostinato to full drums, bass, and a sustained guitar bloom. Emotion: solitude → gathering → awe.

**Visual narrative and environment.** Tensor sheets hang in the curved gallery of the curtain layout, each a translucent wall of tiles. Coherent jade and gold ribbons travel across selected regions; an equal-scale noisy control remains granular and coral-matte. Treat the curtain's true row/column relationships as stained-glass-like bands. The architecture should feel cathedral-sized without replacing the data's matrix geometry with arbitrary masonry.

**Shot sequence and camera.** Begin at one end of the gallery, moving sideways along the arc. On the drum entrance, angle inward to ride a coherent ribbon over a tensor surface. At the final swell, rise above the gallery and show the wave organized across embeddings and Block 0 while Block 1's noisy region remains visibly distinct.

Simulate a 24 mm wide lens with vertical parallax and a slow crane. Pale volumetric shafts fall from above; jade/gold surfaces glow from within, coral stays brief and sparse. Cool teal shadows with luminous cream-gold peaks, soft halation, no harsh contrast.

**Clip prompts.**

- **Gallery:** “Use the curved tensor curtains in the reference as the exact environment: translucent matrix sheets suspended along a broad arc. Slow lateral dolly inside the dark gallery. Soft top light reveals the existing tile rows, deep teal shadows and a few restrained jade highlights. Monumental, reverent, no added columns or lettering.”
- **Wave ride:** “Track close along the reference's coherent tensor patch as a jade-gold shimmer travels through neighboring rows in a continuous wave. Keep the wave aligned to the actual rectangular tile grid and stop at the patch boundary. Subtle camera roll, luminous but not magical fog, preserve all geometry.”
- **Ensemble:** “Crane upward and backward from the same curtain gallery to reveal several parameter sheets at once. Coherent regions glow as ordered ribbons; the nearby noisy tensor stays granular and dim coral. Let the music swell through light and scale alone. No new architecture, no labels.”

**Reference frames.** `:exp coherent-patterns`, `:shade coherence-field`, `:layout curtain`, around steps 800→1000; capture B0.q or an MLP strip alongside the noisy B1.v control. Keep both coherent and noisy regions visible in the wide frame.

**Musical edit and data.** The guitar ostinato can control the lateral camera pulse; reveal the first ribbon on the kick entrance and expand to the ensemble at the cymbal wash. Use per-element spatial coherence and signed changes to decide which regions become flowing ribbons; keep low-coherence updates visibly grainy. The supplied coherent/noise comparison is synthetic and deliberately equal-scale, useful for an honest visual contrast.

---

## 4. Null Garden

**Artistic premise.** A world that can be still is allowed to be still. This ambient short treats identical checkpoints as a garden at night, where the absence of change is a measurable and emotionally generous condition.

**Music.** Deep ambient / minimalist piano, **54 BPM** or half-time pulse. Long reverb, sparse felt-piano notes, nearly inaudible low-frequency breath. Emotion: vigilance → rest → belonging.

**Visual narrative and environment.** A flat, quiet atlas lies beneath a black-blue sky. No false update lights appear. Glimmer's glow settles to muted blue-green; its little ring turns slowly, and it rests beside a tensor landmark. Fine surface detail remains visible, but the scene refuses to invent activity. The camera eases away until the entire model reads as a peaceful, finite place.

**Shot sequence and camera.** A locked wide shot lets the viewer verify stillness. Then a very slow ground-level move approaches Glimmer without changing the parameter surface. End with a gentle pullback and long hold. Use 50 mm spherical framing, deep focus, very slow motion, moon-cool rim and faint neutral fill. Grade near-black navy, soft silver-blue, no flicker or added particles.

**Clip prompts.**

- **Still field:** “Animate the exact atlas reference with almost no movement: identical matrix tiles remain flat and unchanged under a deep navy sky. Locked wide camera, deep focus, soft moon-blue rim light, no flashing, no new particles, no pulsing color, no added geometry. Let subtle film grain be the only motion.”
- **Companion rest:** “Slowly dolly toward the same Glimmer companion resting near the tensor landmark. Its blue-green core and thin wire ring move only slightly; nearby parameter tiles stay perfectly still. Quiet, intimate, cool silver-blue light, preserve the reference shapes and spacing.”
- **Release:** “Ease backward from the resting companion to the full unchanged atlas, holding the same dark scene and geometry. The companion remains a small steady point. No update waves, no glow bursts, no invented stars; a patient ambient ending.”

**Reference frames.** `:exp identical-null`, `:shade delta-flow`, wall; set A and B to the same checkpoint, then capture a wide stillness frame and a closer Glimmer pose. Ensure the captured scrubber pair is genuinely identical.

**Musical edit and data.** Use long dissolves over full bars and make the absence of a cut feel intentional. Do not add beat-synced pulses to the surface. This concept makes a distinct visual claim: the app's identical-null experiment has zero delta, zero sign flips, and quiet Glimmer behavior. Its unusual power is the refusal of generative motion where the data says nothing changed.

---

## 5. The MLP Planet: A Weather System for 64 Neurons

**Artistic premise.** Glimmer descends from the transformer-wide cosmos into one MLP planet. The journey from a data landscape to a single scalar crystal is a change of scale and a revelation that the planet's weather is computational structure.

**Music.** Cinematic orchestral / cosmic electronica, **96 BPM**. Low brass and a slow synth ostinato mark orbital entry; strings and choir-like pads arrive at the mantle; the core is a precise, bright arpeggio rather than a giant explosion. Emotion: wonder → discovery → intimacy.

**Visual narrative and environment.** Start with the surrounding tensor universe, then approach a planet whose crust encodes saliency and delta energy. Dimensional graticule lines mark the 64×32 surface. Quiet regions dissolve first; high-energy continents hold longer. Opening the crust reveals nested shells, 64 neurons, and glowing synaptic filaments. At core altitude, individual weight crystals stand in for exact scalar connections. Glimmer is the tiny scale cue that links each altitude.

**Shot sequence and camera.** Establish a distant planet against the procedural nebula and delicate celestial coordinate grid. Descend through the cyan atmosphere as the crust fractures along data-driven activity. Orbit the mantle to see the 32→64→32 stages and active edge filaments, then pass between two nodes into a macro core shot of one crystal and its outgoing connection.

Use 21 mm for the approach, transitioning to 50 mm at the mantle and 100 mm macro at the core. Volumetric cyan rim with amber positive signal, pink only on temporal flips. Grade deep blue-black with crisp cyan/amber highlights; use thermal-forge orange/crimson or spectral-glass green/cyan for alternate versions.

**Clip prompts.**

- **Orbit:** “Use the reference MLP Planet as the exact celestial body and preserve its shell outline, atmosphere, and surrounding tensor landmarks. Slow approach from wide space through a faint coordinate-grid nebula. Cyan atmospheric rim, restrained amber continents, deep blue-black exposure, cinematic scale, no extra moons or text.”
- **Mantle opening:** “Continue toward the same planet. Let its existing crust dissolve from the quieter regions first, revealing the reference's nested shells and selected synaptic filaments beneath. Orbit slowly at mantle height; active lines brighten in cyan and amber while dim routes stay faint. Preserve node count and topology.”
- **Core:** “Pass from the same mantle between existing neuron nodes into a macro view of one faceted weight crystal and its connected filament. Use shallow depth of field and crisp spectral highlights; a tiny Glimmer companion drifts past as scale. Do not multiply nodes, change the network, or invent labels.”

**Reference frames.** Capture `:planet B0 universe` for the opening, `:planet B0 mantle` with celestial-plasma / activation-flow for shell and edge structure, and `:planet B0 core` for scalar detail. A second mantle frame with temporal-delta and `:exp training-sequence` gives the crust meaningful evolution. If using recorded mode, record the checkpoint provenance in the film notes.

**Musical edit and data.** Let the first orchestral rise time the approach, use the downbeat at the shell dissolve, and align the macro focus rack to a single arpeggio note. The planet's probe activations, GELU gate, edge contribution, signed weight, and temporal delta can drive light and filament prominence. The activation display is the defined local MLP probe over the app's selected embedding rows, not a full language-model response. Use the real 4,096 directed edges; don't ask the generator to create a denser network.

---

## 6. Needle Choir

**Artistic premise.** In a mostly silent machine, a few weights change with disproportionate force. Isolated updates become needle towers in a quiet factory floor; their lack of neighbors is the source of tension.

**Music.** Industrial techno, **128 BPM**. Dry kick, metallic ratchet, clipped sub-bass, and sparse high-frequency impacts; the drop removes most percussion, leaving a few hard transients to correspond to isolated spikes. Emotion: pressure → overload → controlled release.

**Visual narrative and environment.** The wall is an enormous dark fabrication floor. Most scalar tiles lie flat and matte. A small number rise as coral-lit needles, with nearly zero coherence around them. Camera movement is mechanical: rail dolly, right-angle turns, one overhead inspection pass. Do not turn every tile into a skyscraper: the rare event should remain rare.

Use a 28 mm rectilinear lens, hard top light, narrow red-orange practicals, and cold steel-blue shadows. Slight gate weave, restrained grain, sharp contrast and controlled highlight clipping. The spikes are data-driven relief; haze is atmospheric only.

**Shot sequence and camera.** Establish an almost empty plane; a metallic tick wakes one needle. Track past three separated outliers on successive kicks. At the drop, cut to overhead for an exact view of how little of the matrix changed. Finish by returning to the original wide so the outlier scale is honest.

**Clip prompts.**

- **Inspection floor:** “Use the reference wall layout as a precise dark industrial plane of small square parameter tiles. Slow mechanical dolly at low height. Nearly all tiles remain flat and matte; only the existing isolated outliers rise slightly with a restrained coral-red rim. Cold steel-blue shadows, hard overhead light, no extra machinery.”
- **Spike pass:** “Track laterally past the same three separated parameter outliers from the reference, one at a time. Each existing needle catches a short orange-red light pulse on a metallic beat; its neighboring tiles stay quiet and low. Industrial precision, fixed grid, no sparks or debris.”
- **Overhead:** “Crane directly overhead the same matrix and hold a clean inspection composition, making the sparse changed points visibly rare against the unchanged field. Hard-edged light, dark blue-black grade with isolated coral highlights, no camera shake, no new structures.”

**Reference frames.** `:exp sparse-spikes`, `:shade coherence-field`, `:deform bipolar-delta`, wall. Capture the full matrix at B and a closer frame containing several separated outliers; choose Block 1 MLP or B0.o for a readable comparison.

**Musical edit and data.** Fire a brief illumination pulse on selected kick transients, not continuously. The overhead cut at the drop should expose the sparse support. Built-in `sparse-spikes` deliberately changes about 1% of entries with large magnitude while leaving almost all others static. Use per-element delta and coherence to locate the true points; if using a real checkpoint pair, let its actual outlier count set the composition.

---

## 7. Wrapped Return

**Artistic premise.** A signal appears to travel forward through the model, bends around a torus, and returns to where it began. The film makes a model's circular projection feel like a cosmic loop, while preserving which subsystems actually occupy each ring.

**Music.** Analog synthwave / motorik, **112 BPM**. A repeating eighth-note sequencer, warm bass, gated snare, and slowly widening pad. Emotion: momentum → disorientation → recognition.

**Visual narrative and environment.** The torus layout becomes a dark orbital machine: normalization glows as a fine inner ring, attention as the middle band, MLP as the broad outer track; embeddings and output hover at opposite poles. The camera follows a single signed-change ribbon across the two block arcs and returns to the starting landmark. Glimmer keeps pace just outside the orbit.

Use a 40 mm lens, smooth circular dolly, a few perfectly timed whip pans at phrase boundaries, and no handheld shake. Neon cyan and amber with occasional magenta reversal, deep black-violet shadows, mild analog bloom and subtle scan-like texture without fake HUD text.

**Shot sequence.** Begin at the embedding halo. Descend to the attention ring and follow one arc through Block 0 and Block 1. Make a seamless match cut at the opposite pole into output; let a camera roll imply a return, then close on the original embedding angle with Glimmer passing through frame.

**Clip prompts.**

- **Orbit start:** “Use the reference torus layout as a strict map: preserve its inner normalization ring, middle attention band, outer MLP band, two block arcs, and polar halos. Smooth orbital dolly from the embedding pole, cyan and amber rim lights, dark violet void, no extra rings.”
- **Follow:** “Continue the same orbit along the existing attention ring and block arcs. A narrow signed-change ribbon travels over the actual tiled surface from cyan to amber, with a single pink flash only where the reference shows a polarity flip. Even motorik camera speed, clean geometric continuity.”
- **Return:** “Complete the circular move back to the original embedding pole and match the first composition. Glimmer's small ringed form crosses the near foreground, following the same orbit. Let cyan and amber highlights resolve into a quiet stable glow. Preserve the torus structure; no interface graphics.”

**Reference frames.** `:layout torus`, `:exp training-sequence`, `:shade delta-flow`; capture the embedding/output poles and an attention-to-MLP arc with Glimmer visible. If actual parameter change is needed, set A/B to a specific pair and note those endpoints.

**Musical edit and data.** Make each block arc one phrase; cut or whip-pan at an eight- or sixteen-bar boundary. Use the same camera landmark at the beginning and end for a loopable music-video ending. The torus is a designed projection, not a literal claim that transformer computation loops in a ring. Data-derived light can still follow signed deltas and subsystem identity exactly.

---

## 8. Embedding Weather

**Artistic premise.** Before the architecture becomes a circuit, it gathers its first weather: token and position embeddings condense from diffuse noise into repeated waveforms. The tied output view becomes a distant echo of the same landscape.

**Music.** Shoegaze / dream pop, **76 BPM**. Washed guitar, soft kick, breathy vocal texture, and a slowly brightening chorus. Emotion: drifting → recognition → wistful arrival.

**Visual narrative and environment.** Begin with the embedding rows as a dim ocean of small values. During warmup, Fourier-like bands crystallize into visible wave patterns; position rows ripple on a different phase. Drift through the curved gallery and see the output projection echo the token embedding. The similarity comes from the actual tied output weights in the catalog, represented as a second view, not an invented narrative connection.

Use 32 mm spherical lens, a slow floating crane just above the surface, soft diffusion and shallow haze. Blue-green shadows, pale peach and cream highlights, very soft chromatic fringe at the brightest edges. The motion should feel aqueous, but tiles remain discrete and matrix aligned.

**Shot sequence.** Start with a wide wall view barely resolving the embedding sheets. Move close as the band pattern sharpens with the guitar swell. Transition to curtain layout on the chorus and travel toward the output halo, where the tied view appears as a visual rhyme. End in a soft overexposed flare rather than a literal dissolve of the data.

**Clip prompts.**

- **Early field:** “Use the atlas embedding sheet as an exact tiled ocean under blue-green dusk. Float slowly just above its surface as low relief and soft highlights become legible. Keep the rows and columns discrete, with a little atmospheric haze and no waves that distort the grid.”
- **Crystallizing bands:** “Continue close to the same embedding matrix. Let pale peach and cream light reveal its existing sinusoidal bands gradually, like weather condensing into a pattern. Gentle shoegaze diffusion, slow camera drift, preserve all cell positions and avoid adding symbols or text.”
- **Echo:** “Pull from the embedding sheet through the curved gallery toward the output view, using a soft visual match between the tied token-weight patterns. Maintain the exact curtain geometry and dark teal surroundings. Finish on a warm, hazy highlight with no new scene elements.”

**Reference frames.** `:exp training-sequence`, `:step 0 400`, `:shade state-echo`, wall for the wide and `:layout curtain` for the travel frame. Capture token embedding and the tied output view at the same pair of steps.

**Musical edit and data.** The guitar swell can control a gradual contrast lift as warmup advances. Use 0→400 for early crystallization and a later pair for the echo, with one complete bar per morph. The repository's synthetic trajectory explicitly builds periodic motifs during warmup and later grokking; its `output.weight` is tied to `token.weight`, so the mirrored composition has a real data basis.

---

## 9. Phase-Space Fever Dream

**Artistic premise.** Reorder the universe by what its values do. Parameters leave their architecture and become a cloud organized by starting state, signed change, and neighborhood coherence. This is the most abstract film: its geography is an analytical question.

**Music.** Psychedelic electronica / broken-beat, **118 BPM**. Skittering percussion, stereo delay, elastic bass, and a brief meter-feel shift at the middle. Emotion: disorientation → exhilaration → lucid insight.

**Visual narrative and environment.** In phase-scatter, unchanged values hover around a zero-change plane; sparse incoherent spikes occupy a different depth from coherent waves. A small number of selected tensor elements can be traced back through a morph into wall layout, revealing that the phase-space cloud and the matrix floor are two projections of the same scalar population. The final shot alternates between views without losing one selected element.

Use a 24 mm lens with a controlled spiraling dolly, a few lens-axis passes through the cloud, and a precisely motivated 90-degree roll. Bright spectral cyan, acid jade, gold, and short coral accents over near-black. Localized prism refraction and temporal smear are acceptable; do not smear the data into an unstructured nebula.

**Shot sequence.** Establish the whole phase-space cloud from one side of the zero plane. Spiral around the X/Y/Z relationship as coherent and incoherent regions separate. On a snare fill, morph the camera view (not the data) back to wall layout around a selected point, then return to scatter on the final downbeat.

**Clip prompts.**

- **Cloud:** “Use the reference phase-scatter as a cloud of individual faceted scalar points around its visible zero-change plane. Slow controlled spiral from one side, with coherent jade-gold clusters separated in depth from sparse coral points. Preserve the existing axes and distribution; no stars, equations, or labels.”
- **Separation:** “Continue the same cloud and orbit through its three-dimensional depth. Let a coherent ribbon of points catch acid-jade light while isolated points remain coral and distinct. Brief spectral refraction at the lens edge, but keep every point crisp and in its original position.”
- **Projection return:** “Move toward the selected point in the scatter reference and match its position into the corresponding tile in the wall-layout reference, as if the same scalar has two coordinate systems. Clean geometric match transition, then pull back slightly. Do not invent a connecting line or alter the point.”

**Reference frames.** `:exp coherent-patterns`, `:layout scatter`, `:shade coherence-field` for coherent/noisy structure; also capture `:layout wall` with one tensor element selected. A localized-patch pair is an alternate reference for a crisp cluster. Scatter is pair-dependent, so capture the exact A/B endpoints you intend to animate.

**Musical edit and data.** Use stereo percussion to suggest orbit direction, but let cuts land on the bar rather than random flashes. The snare fill triggers the scatter-to-wall projection change; a final downbeat returns to phase-space. Use the actual scatter coordinates and per-element coherence/change values as positions and color, with the selected tensor coordinate as the continuity anchor. This architecture-derived three-axis space is a uniquely Tensor Atlas visual: it cannot be inferred from a generic neural-network illustration.

---

## 10. Glimmer Finds the Way Home

**Artistic premise.** A small companion wanders through a changing model, notices a coherent region, and follows its own glow back toward the camera. The emotional center is not a dramatic algorithmic revelation but the feeling of being accompanied through a difficult, immense place.

**Music.** Indie folk / intimate singer-songwriter, **84 BPM**. Fingerpicked guitar, quiet voice, brushed percussion entering in the second verse, and a harmony line in the final chorus. Emotion: loneliness → companionship → gentle confidence.

**Visual narrative and environment.** Keep the transformer immense and Glimmer consistently small. It begins near the camera in a curtain gallery, looks toward selected changes, and occasionally explores a nearby tensor landmark. At a coherent MLP strip, its glow shifts to jade; at a sign flip it brightens pink for a brief reaction; later it returns to a calm cyan/amber blend and floats close to the viewer. The camera follows the architecture, not Glimmer's gaze alone.

Use a 50 mm lens with intimate focus, slow handheld-like steadiness rather than shake, and gentle rack focus between Glimmer and the tensor field. Warm practical amber against cool cyan-blue surroundings; soft bloom, film grain, natural shadows. Keep the companion's faceted body, ring, two motes, and small fins consistent across shots.

**Shot sequence.** Start with Glimmer in the foreground and a vast tensor wall out of focus. Rack focus to a changed region and let Glimmer turn toward it. Follow from behind as it moves along curtain sheets to a coherent ribbon. At the final chorus, let it turn back toward the lens as camera pulls away to reveal the total scale of the atlas.

**Clip prompts.**

- **First look:** “Use the exact Glimmer companion from the reference: small faceted luminous core, thin tilted orbital ring, two tiny motes and paired fins. It floats in the foreground while a vast tiled transformer wall stays softly out of focus. Slow rack focus from Glimmer to the matrix, intimate warm-cool lighting, no redesign.”
- **Following change:** “Track gently behind the same Glimmer as it drifts toward the existing coherent tensor patch in the curtain gallery. Its core shifts from cyan toward soft jade as it looks at the patch; the tensor ribbon brightens subtly along its real rows. Preserve the gallery and companion proportions.”
- **Return:** “The same Glimmer turns toward camera and floats near the lens as the camera slowly retreats, revealing the enormous curved atlas behind it. A restrained pink pulse fades back to calm cyan and amber. Tender indie-film mood, soft bloom, keep the geometry and character identical.”

**Reference frames.** `:exp coherent-patterns`, `:layout curtain`, `:shade coherence-field`, `:glimmer on`; capture Glimmer by the coherent B0 MLP region. Add a close sign-reversal frame with Glimmer for the brief pink reaction, plus a wide wall image for the ending scale shot.

**Musical edit and data.** Place Glimmer's first gaze shift at the verse turn, its jade discovery on the brushed-percussion entrance, and the camera's retreat across the final chorus. Follow the companion's current change-driven target rather than animating arbitrary curiosity: its candidate regions come from changed tensors and architectural landmarks, and the visual response is grounded in sign, coherence, and energy. For repeatable shot matching, use the same experiment/endpoints because the exploratory sequence is seeded from those identifiers. The creature can be expressive, but it never edits the parameter data or steers the camera.

---

## Practical production notes

- Treat each video model output as a camera, light, and atmosphere pass over a supplied atlas reference. If it changes matrix topology, re-render or re-prompt rather than presenting the altered network as the source visualization.
- Use an establishing reference that shows which layout is active. A close-up alone can turn a tensor tile into generic sci-fi terrain and lose the distinctive mapping.
- Keep generator movement slower than the musical edit. Short clips with one main action—approach, orbit, pass, reveal—tend to preserve geometry better than prompts with many simultaneous transformations.
- Record the experiment, layout, shader, deform mode, endpoints, selected tensor or coordinate, and MLP probe alongside each captured reference. For recorded source, save its checkpoint identifiers. This makes a cinematic moment reproducible and separates actual data-derived structure from the art direction layered over it.
- Let the soundtrack drive the edit and camera timing. Parameter color, relief, activation, and connectivity should continue to come from the selected Atlas state rather than being repainted to match a beat.

The most distinctively Tensor Atlas ideas here are the zero-crossing passage, the mapped shift from matrix coordinates to three-axis phase-space, the planet's progressive cosmic-to-scalar descent, and the null-change garden. They depend on the atlas's particular combination of element identity, checkpoint time, spatial coherence, and probe-level connectivity; they are not generic “AI brain” imagery.
