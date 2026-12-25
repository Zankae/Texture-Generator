# Texture Generator (v10)

GPU-accelerated procedural texture generator Progressive Web App built for **PC Desktop**, **Tablet**, and **Phone**.

- **Original standalone HTML:** `original/texture-generator.html`
- **Live PWA:** `https://zankae.github.io/Texture-Generator/`

## Features

- **4-Tier Level of Detail (LOD) Engine**: cycle seamlessly between **Low** (Pixel Art with ordered dithering, sel-out outlines & curated retro palettes), **Medium** (Painterly Oil with 5 studio brush profiles, wet smudge, anisotropic Kuwahara blend & sculpted impasto), **High** (Detailed 3D curved grass ribbons), and **Max** (Ultra Botanical 6-segment arched blades with leaf veins, backlit subsurface glow & ground thatch) — all anchored to the exact same terrain heightmap, tuft layout, wind field, and seed.
- **WebGL2 GPU Multi-Layer Pipeline**: independent GPU framebuffer layers for Terrain Heightmap, Ground/Soil, Instanced Grass Blades, Other Plants (3- & 4-leaf clover flecks, 5 meadow weed species, and 5 small wildflower species with layered cast shadows), a `<0.5ms` Compositor, and a `<0.1ms` GPU Baked Playback Blit pass.
- **GPU-Baked Looping Wind Animation**: seamless tile-safe and loop-safe traveling wind gusts, blade flutter, wind swirl, gust wave scale, plant sway, drifting cloud shadows, and expanding raindrop ripples. All frames bake cleanly off-screen into a VRAM texture cache before playback starts — eliminating half-rendered frames and stutter on both PC and iPad Pro. Includes selectable **Preview Quality** presets (`256px`, `512px`, `1K`, `Full`) for fast viewport iteration while always exporting at full resolution, locked playback FPS (`8–30 fps`), live playback speed scaling, and instant frame scrubbing.
- **Real-Time Weather & Surface Physics**: instant GPU-driven **Surface Wetness**, heightmap-pooled **Rain Puddles** with tile-seamless **Rain Ripples**, **Morning Dew** droplets, and two-stage **Frost & Snow** accumulation — propagating physically across Color, Normal, Height, Roughness, Ambient Occlusion, and the 3D Preview.
- **Full 5-Channel PBR Material Suite**: inspect and export **Color (Albedo)**, **Normal** (OpenGL tangent-space), **Height**, **Roughness**, and **Ambient Occlusion** maps with live `1×1` through `4×4` seamless tile previews and toggleable seam guides.
- **Interactive 3D PBR Material Preview**: real-time WebGL2 GGX PBR renderer with **Terrain**, **Sphere**, and **Plane** meshes, vertex height displacement, Smooth & Voxel DDA **Parallax Occlusion Mapping (POM)** with micro self-shadowing, and an orbiting sun light.
- **Split-Screen Material Compare**: drag a live vertical wipe across the 2D canvas to compare **PBR Channels** side-by-side in real time (e.g. Color vs. Normal, Height, Roughness, or AO) or pin an **A/B Snapshot** to compare before and after any parameter, weather, lighting, or LOD change.
- **24-Hour Time of Day & 88 Parameters**: single macro Time-of-Day slider driving sun azimuth, elevation, shadow length, color grading, and soil tone alongside 88 organized parameters across 12 collapsible studio sections.
- **32px–8K PNG, Flipbook Sprite Sheets & Multi-LOD Animated ZIP Packs**: single-tile PNG export from `32px` pixel art up to seamless 2×2 UV-quadrant stitched **8K (`8192×8192`)**, one-click **Flipbook Sprite Sheet** PNG export, and a zero-dependency Multi-LOD PBR ZIP builder with quick game bundles (`Game LOD 8K→128px`, `4K→64px Pack`, `Pixel Mips`, `Anim LOD 1K→128px`). Animated Multi-LOD ZIPs organize each LOD into its own clean folder (`LOD0_high_1K/`, `LOD1_medium_512px/`, etc.) containing numbered frame sequences and/or flipbooks plus a root `manifest.json`.
- **Custom Presets & Offline-Ready PWA**: save named presets with thumbnails, LOD tier, resolution, seed, and pinned favorites; split workspace with image-only pinch/wheel zoom & pan; silent auto-update service worker.

## Architecture

- `src/engine/webglGrassEngine.ts` — WebGL2 multi-layer procedural renderer, 4-tier LOD blade & plant shaders, compositor, weather/surface physics, off-screen GPU animation frame baker & `<0.1ms` playback blit, 5-channel PBR synthesis, and 8K quadrant stitcher.
- `src/engine/schema.ts` — Parameter schema (88 parameters across 12 sections), LOD resolution tables, PBR channel metadata, and minimal GPU dirty-scope routing.
- `src/engine/timeOfDay.ts` — 24-hour keyframe lighting and atmospheric grading curve.
- `src/components/Material3DPreview.tsx` — Standalone WebGL2 3D PBR viewer with GGX lighting, height displacement, and Smooth / Voxel DDA POM.
- `src/components/ZoomableCanvasViewport.tsx` — Deterministic square stage with pointer pinch/wheel zoom, pan, and `1:1` pixel inspection.
- `src/components/DownloadMenu.tsx`, `src/utils/animationExport.ts` & `src/utils/zipBuilder.ts` — Single PNG, Flipbook Sprite Sheet assembler, animation preview quality math, and streaming PKZIP (STORE) Multi-LOD PBR & Animation bundle exporter.
- `src/components/StudioSidebar.tsx` & `src/components/PresetDropdown.tsx` — Collapsible parameter studio, inline baked animation transport & quality controls, and persistent custom preset manager (`src/presets/presetStore.ts`).

## Development & Deployment

```bash
npm install
npm run dev      # Start local dev server on http://localhost:3000
npm run lint     # Type-check with TypeScript (tsc --noEmit)
npm run build    # Production PWA build to dist/
```

GitHub Pages deployment is automated via `.github/workflows/deploy-pages.yml` on pushes to `main` (setting `VITE_BASE_PATH` to `/<repo-name>/`).
