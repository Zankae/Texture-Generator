# Texture Generator — Meadow Studio (PWA)

Procedural grass texture generator Progressive Web App built for **PC Desktop**, **iPad Pro**, and **Android Phone**.

- **Original standalone HTML:** preserved at `original/texture-generator.html`
- **Live GitHub Pages URL (after pushing to `Zankae/Texture-Generator`):** `https://zankae.github.io/Texture-Generator/`

## Features

- 36 procedural grass parameters across 5 collapsible categories
- 6 curated presets (Plush Meadow, Putting Green, Wild Prairie, Velvet Moss, Wind-Swept, Dry Autumn)
- 1K, 2K, 3K, and 4K resolution rendering with non-blocking progress and PNG export
- Exact toroidal seamless tiling with 2×2 preview and seam guides
- Full offline support via Service Worker & installable PWA UI (Chromium / Android install prompt + iPad / iOS Safari Add to Home Screen guide)

## GitHub Pages Deployment

The included `.github/workflows/deploy-pages.yml` automatically builds and publishes the PWA whenever you push to `main`:

1. Sync this project to `https://github.com/Zankae/Texture-Generator`.
2. In your repository on GitHub, open **Settings → Pages**.
3. Under **Build and deployment → Source**, choose **GitHub Actions**.
4. Your PWA will deploy to `https://zankae.github.io/Texture-Generator/`.
