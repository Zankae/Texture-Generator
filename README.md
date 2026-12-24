# Texture Generator (v4)

GPU-accelerated procedural texture generator Progressive Web App built for **PC Desktop**, **iPad Pro**, and **Android Phone**.

- **Original standalone HTML:** `original/texture-generator.html`
- **Live PWA:** `https://zankae.github.io/Texture-Generator/`

## Features

- **WebGL2 GPU Multi-Layer Engine**: independent GPU framebuffer layers for Terrain Heightmap, Ground/Soil, Instanced 3D Grass Blades, Clover/Wildflower Flecks, and Color/Cloud Compositing
- **True Incremental Layer Updates**: dragging color, cloud shade, clover flecks, or ground/soil sliders only updates that exact GPU layer at full resolution (up to 4K) in milliseconds without rebuilding grass blades
- **Fast High-Resolution Iteration**: real-time GPU instanced grass generation at 1K–4K up to 500% density with seamless tiling and GPU-native 2×2 preview
- **Custom Presets**: save named presets with thumbnails and favorites pinned to the top
- **Cross-Device Split Workspace**: simultaneous live image + controls on desktop, tablet, and phone with image-only pinch/wheel zoom & pan (UI zoom locked)
- **Offline-Ready PWA** with silent auto-update on reload
