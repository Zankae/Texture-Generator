# Texture Generator (v13)

GPU-accelerated procedural PBR texture generator Progressive Web App built for **PC Desktop**, **Tablet**, and **Phone**. Designed around an extensible multi-material workspace tab architecture (currently featuring the **Grass** procedural generator, with shared 2D/3D inspection, PBR, animation, preset, and export pipelines ready for additional texture types).

- **Original prototype HTML:** `original/texture-generator.html`
- **Live PWA:** `https://zankae.github.io/Texture-Generator/`

## Features

- **3 Unified Art Styles (`Raw`, `Painterly`, `Stylized`)**:
  - **Raw**: high-detail procedural rendering (in the Grass generator: 6-segment cubic-arched botanical blades with raised central midribs, parallel leaf veins, backlit subsurface glow, multi-scale SDF pebbles, and ground thatch).
  - **Painterly**: oil brushwork with 5 studio brush profiles (`Flat Hog`, `Round Dab`, `Palette Knife`, `Fan Brush`, `Gouache`), 5 paint styles (`Classic Oil`, `Wet-on-Wet`, `Impressionist`, `Ghibli`, `Heavy Impasto`), oil blend, wet paint, smudge, pigment mix, and sculpted impasto relief.
  - **Stylized**: cartoon/anime/illustration rendering with 5 art directions (`Anime Meadow`, `Cel Cartoon`, `Ghibli Lush`, `Comic Ink`, `Pastel Art`), cel tone bands, shade softness, clump simplification, hue-shifted color ramps, rim & specular pop, and tinted ink outlines.
  - All three styles share the exact same underlying heightmap, spatial layout, seed, and seamless tiling math for instant, coherent switching.
- **True `16px` to Genuine `8K` (`8192×8192`) Resolution Pipeline**: 15 selectable output resolutions (`16px`, `32px`, `48px`, `64px`, `96px`, `128px`, `192px`, `256px`, `384px`, `512px`, `1K`, `2K`, `3K`, `4K`, `8K`). Below `512px`, textures are area-averaged via hardware mipmap downsampling from a supersampled GPU buffer so every step down preserves crisp contrast with zero aliasing. Genuine `8K` renders through a memory-safe 4×4 chunked GPU quadrant atlas paired with a hardware-zoomed viewport presenter (2048px mipmapped overview when zoomed out + native 4×4096px quadrants when zoomed in) and a low-memory streaming 24-bit RGB PNG encoder safe on both desktop and mobile/iPad GPUs.
- **WebGL2 Multi-Layer GPU Pipeline**: independent framebuffer passes for Terrain Heightmap, cached Weather & Organic Flow LUTs, Ground/Surface base, Instanced Surface/Grass layers, Secondary Botanical Plants (3- & 4-leaf clovers, 5 meadow weed species, and 5 wildflower species with matching cast shadows), a `<0.5ms` modular style/PBR compositor, and minimal dirty-scope incremental updates (`composite`, `clover`, `ground`, `grass`, `all-lit`, `terrain`).
- **Full-Resolution GPU-Baked Looping Animation (2D & 3D)**: seamless loop-safe and tile-safe animation (wind gusts, blade flutter, wind swirl, gust wave scale, plant sway, drifting cloud shadows, and expanding raindrop ripples) with selectable loop frame counts (`8–32` in studio, `4–32` in export), locked playback FPS (`8–30 fps`), live playback speed scaling, and instant frame stepping/scrubbing. Frames bake completely off-screen at the active workspace resolution using an automatic 3-tier memory-safe cache:
  - **Tier 1 (`≤ 4K` within VRAM budget)**: direct GPU RGBA8 textures for `<0.1ms` playback.
  - **Tier 2 (`≤ 4K` beyond VRAM budget)**: GPU-resident instant proxy textures for 60fps full view + exact full-resolution zero-flip Blobs on zoom.
  - **Tier 3 (genuine `8K`)**: GPU-resident mipmapped overview frames for 60fps zoomed-out playback + on-demand visible quadrant decoding when zoomed in.
  - In **3D View**, all 5 PBR maps bake per frame for live animated 3D playback.
- **Real-Time Weather, Realistic Water Optics, Freezing Ice & Motion Damping**: instant GPU-driven **Surface Wetness**, physically level **Rain Puddles** with depth-aware emergence, **Beer-Lambert depth absorption**, refracted underwater beds & caustics, shoreline meniscus edges, directional sky/cloud/sun-glint Fresnel reflections, tile-seamless **Rain Ripples**, **Morning Dew** droplets, and two-stage **Frost & Snow** accumulation. Increasing Frost & Snow progressively freezes puddles from shallow edges inward into translucent blue-white ice sheets with frost marbling and frosted shorelines, freezes dew/sheen into icy rime, and adds **dynamic micro-facet crystal glitter** that shimmers with sun angle, animation playback, and 3D camera motion. Surface motion smoothly damps across dry, damp/frosted, soaked/snow-packed, and drops to zero when submerged or frozen solid.
- **Full 5-Channel PBR Material Suite & Split-Screen Compare**: inspect and export **Color (Albedo)**, **Normal** (OpenGL tangent-space), **Height**, **Roughness**, and **Ambient Occlusion** maps with live `1×1` through `4×4` seamless tile previews and toggleable seam guides. Drag a vertical wipe across the 2D stage for real-time **PBR Split** channel comparison or pin an **A/B Snapshot** to compare before and after any edit.
- **Interactive 3D PBR Material Preview**: standalone WebGL2 GGX PBR viewer with **Terrain**, **Plane**, and freely 360°-orbitable triplanar **Sphere** (equal-area spherified cube) meshes, `1×`/`2×`/`3×` tile repeat, continuous **Relief** displacement and **Parallax Occlusion Mapping (POM)** sliders (Smooth 96-layer + binary search, plus exact 2D Amanatides-Woo Voxel DDA at `≤ 512px`, both with micro self-shadowing), dielectric water & frozen-ice Fresnel reflections, live view-angle snow crystal glitter, an orbiting sun light with a directional indicator, and baked 5-map 3D animation playback.
- **24-Hour Time of Day, Studio Controls & Custom Presets**: macro 24-hour Time-of-Day curve driving sun azimuth, elevation, shadow length, atmospheric grading, and soil tone; 87 organized parameters across 12 collapsible sections in the Grass generator; one-click `INIT` clean 4K Raw noon reset; named custom presets with thumbnails, art style, resolution, seed, tiling state, and pinned favorites; offline-ready PWA with silent auto-update.
- **PNG, Flipbook Sprite Sheets & Multi-Resolution Animated ZIP Packs**: single-tile PNG export (`16px`–`8K`), one-click **Flipbook Sprite Sheet** PNG export (automatically capped to safe device sheet dimensions), and a zero-dependency streaming PKZIP (STORE) **Multi-Resolution PBR & Animation ZIP** builder with quick resolution sets (`Game Set 8K→64px`, `HD Set 4K→256px`, `Full Mips 4K→16px`, `Low-Res 256→16px`), selectable PBR maps, numbered frame sequences and/or flipbook sheets organized into per-resolution folders (`LOD0_raw_4K/`, `LOD1_raw_2K/`, etc.), and a root `manifest.json`.

## Architecture

- `src/App.tsx` & `src/tabs/registry.ts` — Responsive application shell (desktop top tabs, tablet/phone bottom tab bar) and extensible texture generator tab registry.
- `src/tabs/GrassGeneratorTab.tsx` — Grass procedural generator workspace wiring incremental GPU updates, 2D/3D animation baking, split-screen compare, presets, and exports.
- `src/engine/webglGrassEngine.ts` — WebGL2 multi-layer procedural renderer, Raw/Painterly/Stylized shaders, cached terrain/weather/flow LUTs, modular style & 5-channel PBR compositors, mipmap downsampler, 4×4 chunked genuine 8K GPU atlas + hardware-zoomed presenter, and 3-tier off-screen 2D & 5-map 3D animation loop bakers.
- `src/engine/schema.ts` — Shared art styles, 16px–8K resolution tables, 5-channel PBR metadata, legacy workspace migration, and Grass parameter schema (87 parameters across 12 sections) with minimal GPU dirty-scope routing.
- `src/engine/timeOfDay.ts` — 24-hour keyframe lighting and atmospheric color-grading curve.
- `src/components/Material3DPreview.tsx` — Standalone WebGL2 3D PBR viewer with GGX lighting, seamless triplanar spherified-cube projection, continuous Relief & Smooth/Voxel DDA POM sliders, water & ice Fresnel reflections, live snow crystal glitter, baked 5-map 3D animation playback, and an orbiting sun indicator.
- `src/components/ZoomableCanvasViewport.tsx` — Deterministic square stage with pointer pinch/wheel zoom, pan, `1:1` pixel inspection, and frame-locked hardware camera sync for 8K.
- `src/utils/exportPipeline.ts` — Shared flipbook & ZIP export pipeline used by both the Grass and Dirt tabs.
- `src/engine/chunkHalo.ts` — Chunk padding that keeps 8K painterly/stylized output free of seams.
- `src/components/DownloadMenu.tsx`, `src/utils/animationExport.ts`, `src/utils/streamingPngEncoder.ts` & `src/utils/zipBuilder.ts` — Single PNG, low-memory streaming 24-bit RGB PNG encoder for true 8K, Flipbook Sprite Sheet assembler, and zero-dependency PKZIP (STORE) Multi-Resolution PBR & Animation archive builder.
- `src/components/StudioSidebar.tsx`, `src/components/PresetDropdown.tsx` & `src/presets/presetStore.ts` — Collapsible parameter studio, inline baked animation transport controls, and persistent per-tab custom preset storage.
- `src/components/PWAInstallButton.tsx`, `src/components/OfflineIndicator.tsx`, `src/hooks/usePWAInstall.ts` & `src/hooks/useOnlineStatus.ts` — Install prompt (Chromium & iOS/iPadOS guide) and offline status indicator.

## Development & Deployment

```bash
npm install
npm run dev      # Start local dev server on http://localhost:3000
npm run lint     # Type-check with TypeScript (tsc --noEmit)
npm run build    # Production PWA build to dist/
```

GitHub Pages deployment is automated via `.github/workflows/deploy-pages.yml` on pushes to `main` (setting `VITE_BASE_PATH` to `/<repo-name>/`).
