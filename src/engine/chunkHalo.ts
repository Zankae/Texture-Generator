import type { TextureStyle } from './schema';

interface HaloParams {
  oilBrushScale: number;
  oilPaintStyle: number;
  oilSmudge: number;
  oilBlend: number;
  stylizedSimplify: number;
  rainPuddles: number;
}

/** Widest brush anisotropy in the painterly compositors (Palette Knife) */
const MAX_BRUSH_ANISO = 1.85;
const HALO_MARGIN_PX = 16;
const MAX_HALO_PX = 512;

/**
 * Border (in output pixels) each 8K chunk must render beyond its visible area so that brush strokes,
 * smudges, outlines and puddle refraction never sample past the chunk edge and leave a visible seam.
 * The reach mirrors the UV-space sampling radii of the painterly/stylized compositor shaders.
 */
export function computeChunkHaloPx(
  style: TextureStyle,
  p: HaloParams,
  outputRes: number,
  minimumPx: number
): number {
  let reachUv = p.rainPuddles > 0 ? 0.007 : 0;

  if (style === 'painterly') {
    const paintStyle = Math.round(p.oilPaintStyle);
    const unit = Math.min(2.45, Math.max(0.75, 0.72 + p.oilBrushScale * 0.42)) / 380;
    const smudge = Math.min(1.25, p.oilSmudge / 100 + (paintStyle === 1 ? 0.25 : 0));
    const blend = Math.min(
      1,
      p.oilBlend / 100 + (paintStyle === 3 ? 0.14 : paintStyle === 1 ? 0.1 : 0)
    );
    const smudgeReach = smudge > 0.01 ? (1.2 + smudge * 3.1) * 1.36 : 0;
    const blendReach = blend > 0.01 ? (0.65 + blend * 1.35) * (MAX_BRUSH_ANISO + 0.4) : 0;
    reachUv = Math.max(reachUv, unit * Math.max(1, smudgeReach, blendReach));
  } else if (style === 'stylized') {
    const simplify = Math.min(1, p.stylizedSimplify / 100 + 0.14);
    reachUv = Math.max(reachUv, ((0.55 + simplify * 1.15) * Math.SQRT2) / 360);
  }

  const reachPx = reachUv > 0 ? Math.ceil(reachUv * outputRes) + HALO_MARGIN_PX : 0;
  return Math.ceil(Math.min(MAX_HALO_PX, Math.max(minimumPx, reachPx)) / 8) * 8;
}
