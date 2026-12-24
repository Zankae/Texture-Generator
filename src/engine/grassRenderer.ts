import type { GrassParams, TextureResolution } from './schema';

export interface RenderProgress {
  label: string;
  pct: number;
  renderedBlades: number;
  totalBlades: number;
}

export interface RenderOptions {
  canvas: HTMLCanvasElement;
  params: GrassParams;
  resolution: TextureResolution;
  seed: number;
  tile: boolean;
  onStart?: (totalBlades: number) => void;
  onProgress?: (progress: RenderProgress) => void;
  onComplete?: (elapsedSeconds: number, totalBlades: number) => void;
}

export interface RenderHandle {
  cancel: () => void;
}

// =========================================================================
// DETERMINISTIC PRNG (Mulberry32) & PERIODIC 2D GRADIENT NOISE
// =========================================================================
function createPRNG(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface PeriodicNoise {
  noise2D: (x: number, y: number, period: number) => number;
  fbm: (u: number, v: number, baseFreq: number, octaves: number, periodic: boolean) => number;
}

function createPeriodicNoise(seed: number): PeriodicNoise {
  const rand = createPRNG(seed);
  const perm = new Uint8Array(512);
  const p = new Uint8Array(256);
  for (let i = 0; i < 256; i++) p[i] = i;
  for (let i = 255; i > 0; i--) {
    const j = (rand() * (i + 1)) | 0;
    const tmp = p[i];
    p[i] = p[j];
    p[j] = tmp;
  }
  for (let i = 0; i < 512; i++) perm[i] = p[i & 255];

  const gradX = [1, -1, 1, -1, 1, -1, 0, 0];
  const gradY = [1, 1, -1, -1, 0, 0, 1, -1];

  function fade(t: number): number {
    return t * t * t * (t * (t * 6 - 15) + 10);
  }

  function lerp(a: number, b: number, t: number): number {
    return a + (b - a) * t;
  }

  function noise2D(x: number, y: number, period: number): number {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const xf = x - xi;
    const yf = y - yi;

    let x0: number, x1: number, y0: number, y1: number;
    if (period > 0) {
      x0 = ((xi % period) + period) % period;
      y0 = ((yi % period) + period) % period;
      x1 = (x0 + 1) % period;
      y1 = (y0 + 1) % period;
    } else {
      x0 = xi & 255;
      y0 = yi & 255;
      x1 = (x0 + 1) & 255;
      y1 = (y0 + 1) & 255;
    }

    const u = fade(xf);
    const v = fade(yf);

    const aa = perm[(perm[x0 & 255] + (y0 & 255)) & 255] & 7;
    const ab = perm[(perm[x0 & 255] + (y1 & 255)) & 255] & 7;
    const ba = perm[(perm[x1 & 255] + (y0 & 255)) & 255] & 7;
    const bb = perm[(perm[x1 & 255] + (y1 & 255)) & 255] & 7;

    const n00 = gradX[aa] * xf + gradY[aa] * yf;
    const n10 = gradX[ba] * (xf - 1) + gradY[ba] * yf;
    const n01 = gradX[ab] * xf + gradY[ab] * (yf - 1);
    const n11 = gradX[bb] * (xf - 1) + gradY[bb] * (yf - 1);

    return lerp(lerp(n00, n10, u), lerp(n01, n11, u), v);
  }

  function fbm(u: number, v: number, baseFreq: number, octaves: number, periodic: boolean): number {
    let val = 0;
    let amp = 0.5;
    let freq = Math.max(1, Math.round(baseFreq));
    let norm = 0;
    for (let o = 0; o < octaves; o++) {
      val += amp * noise2D(u * freq, v * freq, periodic ? freq : 0);
      norm += amp;
      amp *= 0.5;
      freq *= 2;
    }
    return (val / norm) * 0.5 + 0.5;
  }

  return { noise2D, fbm };
}

// =========================================================================
// COLOR ENGINE (Calibrated Natural Meadow Palette + HSL Adjustments)
// =========================================================================
const BASE_PALETTE = [
  { t: 0.0, r: 10, g: 19, b: 5 },
  { t: 0.16, r: 22, g: 37, b: 10 },
  { t: 0.32, r: 35, g: 57, b: 15 },
  { t: 0.48, r: 51, g: 80, b: 21 },
  { t: 0.64, r: 68, g: 102, b: 28 },
  { t: 0.78, r: 87, g: 124, b: 37 },
  { t: 0.9, r: 112, g: 147, b: 49 },
  { t: 1.0, r: 142, g: 174, b: 70 },
];

function rotateHueRGB(r: number, g: number, b: number, deg: number): [number, number, number] {
  if (deg === 0) return [r, g, b];
  const rad = (deg * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);
  const k = 1 / 3;
  const sq = Math.sqrt(k);
  const m00 = cosA + (1 - cosA) * k;
  const m01 = k * (1 - cosA) - sq * sinA;
  const m02 = k * (1 - cosA) + sq * sinA;
  const m10 = k * (1 - cosA) + sq * sinA;
  const m11 = cosA + k * (1 - cosA);
  const m12 = k * (1 - cosA) - sq * sinA;
  const m20 = k * (1 - cosA) - sq * sinA;
  const m21 = k * (1 - cosA) + sq * sinA;
  const m22 = cosA + k * (1 - cosA);
  return [
    r * m00 + g * m01 + b * m02,
    r * m10 + g * m11 + b * m12,
    r * m20 + g * m21 + b * m22,
  ];
}

function sampleBladeColor(
  t: number,
  warmth: number,
  variant: number,
  p: GrassParams,
  macroMul: number,
  isTipSpec: boolean
): string {
  if (t < 0) t = 0;
  if (t > 1) t = 1;

  let s0 = BASE_PALETTE[0];
  let s1 = BASE_PALETTE[BASE_PALETTE.length - 1];
  for (let i = 0; i < BASE_PALETTE.length - 1; i++) {
    if (t >= BASE_PALETTE[i].t && t <= BASE_PALETTE[i + 1].t) {
      s0 = BASE_PALETTE[i];
      s1 = BASE_PALETTE[i + 1];
      break;
    }
  }
  const f = (t - s0.t) / (s1.t - s0.t || 1);
  let r = s0.r + (s1.r - s0.r) * f;
  let g = s0.g + (s1.g - s0.g) * f;
  let b = s0.b + (s1.b - s0.b) * f;

  const cv = p.colorVar / 100;
  r += warmth * 15 * cv;
  g += warmth * 8 * cv;
  b -= warmth * 5 * cv;

  if (variant === 1) {
    r -= 14;
    g += 6;
    b += 11;
  } else if (variant === 2) {
    const dr = 122 + t * 44;
    const dg = 116 + t * 36;
    const db = 54 + t * 20;
    r = r * 0.25 + dr * 0.75;
    g = g * 0.25 + dg * 0.75;
    b = b * 0.25 + db * 0.75;
  }

  if (p.hueShift !== 0) {
    const rot = rotateHueRGB(r, g, b, p.hueShift);
    r = rot[0];
    g = rot[1];
    b = rot[2];
  }

  const sat = p.saturation / 100;
  if (sat !== 1) {
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    r = lum + (r - lum) * sat;
    g = lum + (g - lum) * sat;
    b = lum + (b - lum) * sat;
  }

  const bri = (p.brightness / 100) * macroMul;
  r *= bri;
  g *= bri;
  b *= bri;

  if (isTipSpec && p.tipSpecular > 0) {
    const sp = (p.tipSpecular / 100) * 38;
    r += sp * 0.92;
    g += sp * 1.0;
    b += sp * 0.65;
  }

  const maxLum = 152 + (p.tipClamp / 100) * 86;
  const curMax = Math.max(r, g, b);
  if (curMax > maxLum) {
    const k = maxLum / curMax;
    r *= k;
    g *= k;
    b *= k;
  }

  r = r < 5 ? 5 : r > 245 ? 245 : r | 0;
  g = g < 8 ? 8 : g > 248 ? 248 : g | 0;
  b = b < 3 ? 3 : b > 235 ? 235 : b | 0;
  return `rgb(${r},${g},${b})`;
}

// Shared offscreen soil canvas to avoid reallocation across renders
let sharedSoilCanvas: HTMLCanvasElement | null = null;
function getSoilCanvas(): HTMLCanvasElement {
  if (!sharedSoilCanvas) {
    sharedSoilCanvas = document.createElement('canvas');
  }
  return sharedSoilCanvas;
}

function renderSoilUnderlayer(
  ctx: CanvasRenderingContext2D,
  res: number,
  p: GrassParams,
  seed: number,
  tile: boolean,
  noise: PeriodicNoise
): void {
  const soilCanvas = getSoilCanvas();
  const soilCtx = soilCanvas.getContext('2d', { alpha: false });
  if (!soilCtx) return;

  const sRes = Math.min(res, 1024);
  soilCanvas.width = sRes;
  soilCanvas.height = sRes;
  const img = soilCtx.createImageData(sRes, sRes);
  const data = img.data;
  const rand = createPRNG(seed + 101);

  const soilBri = 0.35 + (p.soilBrightness / 100) * 1.65;
  const bareAmt = p.bareSoil / 100;
  const macroAmt = p.macroShade / 100;
  const inv = 1 / sRes;

  for (let y = 0; y < sRes; y++) {
    const v = y * inv;
    for (let x = 0; x < sRes; x++) {
      const u = x * inv;
      const idx = (y * sRes + x) * 4;

      const grain = rand();
      const g2 = grain * grain;
      let r = (10 + g2 * 13) * soilBri;
      let g = (17 + g2 * 16) * soilBri;
      let b = (6 + g2 * 7) * soilBri;

      if (bareAmt > 0.001) {
        const patch = noise.fbm(u, v, 5, 3, tile);
        const thresh = 1.0 - bareAmt * 0.92;
        if (patch > thresh) {
          const m = Math.min(1, (patch - thresh) / 0.14);
          const sr = (46 + grain * 26) * soilBri;
          const sg = (35 + grain * 18) * soilBri;
          const sb = (22 + grain * 12) * soilBri;
          r = r + (sr - r) * m;
          g = g + (sg - g) * m;
          b = b + (sb - b) * m;
        }
      }

      if (macroAmt > 0.001) {
        const shade = noise.fbm(u + 0.37, v + 0.19, 3, 2, tile);
        const mul = 1 - macroAmt * 0.45 * (1 - shade);
        r *= mul;
        g *= mul;
        b *= mul;
      }

      data[idx] = r > 255 ? 255 : r | 0;
      data[idx + 1] = g > 255 ? 255 : g | 0;
      data[idx + 2] = b > 255 ? 255 : b | 0;
      data[idx + 3] = 255;
    }
  }

  soilCtx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(soilCanvas, 0, 0, res, res);
}

interface MicroTufts {
  count: number;
  tuftX: Float32Array;
  tuftY: Float32Array;
  tuftScale: Float32Array;
  tuftTint: Float32Array;
  cellW: number;
}

function buildMicroTufts(res: number, p: GrassParams, seed: number): MicroTufts {
  const rand = createPRNG(seed + 307);
  const cells = Math.max(8, Math.round(64 / p.grassScale));
  const cellW = res / cells;
  const count = cells * cells;

  const tuftX = new Float32Array(count);
  const tuftY = new Float32Array(count);
  const tuftScale = new Float32Array(count);
  const tuftTint = new Float32Array(count);

  let idx = 0;
  for (let gy = 0; gy < cells; gy++) {
    for (let gx = 0; gx < cells; gx++) {
      tuftX[idx] = (gx + 0.08 + rand() * 0.84) * cellW;
      tuftY[idx] = (gy + 0.08 + rand() * 0.84) * cellW;
      tuftScale[idx] = 0.86 + rand() * 0.28;
      tuftTint[idx] = (rand() - 0.5) * 0.55;
      idx++;
    }
  }
  return { count, tuftX, tuftY, tuftScale, tuftTint, cellW };
}

function drawBladeAt(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  cosA: number,
  sinA: number,
  perpX: number,
  perpY: number,
  projLen: number,
  halfW: number,
  curveAmt: number,
  sBendAmt: number,
  tipTaper: number,
  colBase: string,
  colMid: string,
  colTip: string,
  shadowAlpha: number,
  shadowLen: number,
  sunShX: number,
  sunShY: number
): void {
  const bend = projLen * curveAmt;
  const wave = projLen * sBendAmt;

  const p1x = x + cosA * (projLen * 0.35) + perpX * (bend * 0.24 + wave * 0.55);
  const p1y = y + sinA * (projLen * 0.35) + perpY * (bend * 0.24 + wave * 0.55);

  const p2x = x + cosA * (projLen * 0.7) + perpX * (bend * 0.62 - wave * 0.45);
  const p2y = y + sinA * (projLen * 0.7) + perpY * (bend * 0.62 - wave * 0.45);

  const p3x = x + cosA * projLen + perpX * (bend + wave * 0.15);
  const p3y = y + sinA * projLen + perpY * (bend + wave * 0.15);

  if (shadowAlpha > 0.005) {
    const s0 = shadowLen * 0.08;
    const s1 = shadowLen * 0.38;
    const s2 = shadowLen * 0.72;
    const s3 = shadowLen;

    const sw = halfW * 1.12;
    ctx.fillStyle = `rgba(5, 11, 3, ${shadowAlpha})`;
    ctx.beginPath();
    ctx.moveTo(x + sunShX * s0 + perpX * sw, y + sunShY * s0 + perpY * sw);
    ctx.lineTo(p1x + sunShX * s1 + perpX * sw * 0.75, p1y + sunShY * s1 + perpY * sw * 0.75);
    ctx.lineTo(p2x + sunShX * s2 + perpX * sw * 0.42, p2y + sunShY * s2 + perpY * sw * 0.42);
    ctx.lineTo(p3x + sunShX * s3, p3y + sunShY * s3);
    ctx.lineTo(p2x + sunShX * s2 - perpX * sw * 0.42, p2y + sunShY * s2 - perpY * sw * 0.42);
    ctx.lineTo(p1x + sunShX * s1 - perpX * sw * 0.75, p1y + sunShY * s1 - perpY * sw * 0.75);
    ctx.lineTo(x + sunShX * s0 - perpX * sw, y + sunShY * s0 - perpY * sw);
    ctx.fill();
  }

  const w0 = halfW;
  const w1 = halfW * (0.78 - tipTaper * 0.1);
  const w2 = halfW * (0.56 - tipTaper * 0.24);
  const w3 = halfW * (1 - tipTaper) * 0.42;

  ctx.fillStyle = colBase;
  ctx.beginPath();
  ctx.moveTo(x + perpX * w0, y + perpY * w0);
  ctx.lineTo(p1x + perpX * w1, p1y + perpY * w1);
  ctx.lineTo(p1x - perpX * w1, p1y - perpY * w1);
  ctx.lineTo(x - perpX * w0, y - perpY * w0);
  ctx.fill();

  ctx.fillStyle = colMid;
  ctx.beginPath();
  ctx.moveTo(p1x + perpX * w1, p1y + perpY * w1);
  ctx.lineTo(p2x + perpX * w2, p2y + perpY * w2);
  ctx.lineTo(p2x - perpX * w2, p2y - perpY * w2);
  ctx.lineTo(p1x - perpX * w1, p1y - perpY * w1);
  ctx.fill();

  ctx.fillStyle = colTip;
  ctx.beginPath();
  ctx.moveTo(p2x + perpX * w2, p2y + perpY * w2);
  if (w3 < 0.18) {
    ctx.lineTo(p3x, p3y);
  } else {
    ctx.lineTo(p3x + perpX * w3, p3y + perpY * w3);
    ctx.lineTo(p3x - perpX * w3, p3y - perpY * w3);
  }
  ctx.lineTo(p2x - perpX * w2, p2y - perpY * w2);
  ctx.fill();
}

function drawCloverAt(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  angle: number,
  col: string
): void {
  ctx.fillStyle = col;
  for (let k = 0; k < 3; k++) {
    const a = angle + k * 2.0944;
    const lx = x + Math.cos(a) * r * 0.72;
    const ly = y + Math.sin(a) * r * 0.72;
    ctx.beginPath();
    ctx.arc(lx, ly, r * 0.55, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function render2x2Preview(
  sourceCanvas: HTMLCanvasElement,
  targetCanvas: HTMLCanvasElement,
  resolution: TextureResolution,
  showSeams: boolean
): void {
  const ctx2x2 = targetCanvas.getContext('2d', { alpha: false });
  if (!ctx2x2) return;

  const pSize = Math.min(resolution, 1024);
  if (targetCanvas.width !== pSize || targetCanvas.height !== pSize) {
    targetCanvas.width = pSize;
    targetCanvas.height = pSize;
  }
  const half = pSize / 2;
  ctx2x2.imageSmoothingEnabled = true;
  ctx2x2.drawImage(sourceCanvas, 0, 0, half, half);
  ctx2x2.drawImage(sourceCanvas, half, 0, half, half);
  ctx2x2.drawImage(sourceCanvas, 0, half, half, half);
  ctx2x2.drawImage(sourceCanvas, half, half, half, half);

  if (showSeams) {
    ctx2x2.save();
    ctx2x2.strokeStyle = 'rgba(130, 212, 116, 0.55)';
    ctx2x2.lineWidth = 1.5;
    ctx2x2.setLineDash([6, 6]);
    ctx2x2.beginPath();
    ctx2x2.moveTo(half, 0);
    ctx2x2.lineTo(half, pSize);
    ctx2x2.moveTo(0, half);
    ctx2x2.lineTo(pSize, half);
    ctx2x2.stroke();
    ctx2x2.restore();
  }
}

export function startGrassRender(options: RenderOptions): RenderHandle {
  const { canvas, params: p, resolution: res, seed, tile, onStart, onProgress, onComplete } = options;
  const ctx = canvas.getContext('2d', { alpha: false });

  let cancelled = false;
  let rafId = 0;

  if (!ctx) {
    return { cancel: () => {} };
  }

  canvas.width = res;
  canvas.height = res;

  onProgress?.({
    label: 'Preparing soil bed…',
    pct: 1,
    renderedBlades: 0,
    totalBlades: 0,
  });

  rafId = requestAnimationFrame(() => {
    if (cancelled) return;

    const tStart = performance.now();
    const noise = createPeriodicNoise(seed + 503);

    renderSoilUnderlayer(ctx, res, p, seed, tile, noise);
    const tufts = buildMicroTufts(res, p, seed);

    const numSlices = Math.round(p.depthSlices);
    const baseBladeTarget = Math.round(220000 * (p.density / 100));

    interface SliceLayer {
      z: number;
      w: number;
      count: number;
      tBase: number;
      tMid: number;
      tTip: number;
      lenMul: number;
      wMul: number;
      shadow: number;
    }

    const layers: SliceLayer[] = [];
    let totalWeight = 0;
    for (let s = 0; s < numSlices; s++) {
      const z = (s + 0.5) / numSlices;
      const w = 1.15 - z * 0.45;
      totalWeight += w;
      layers.push({
        z,
        w,
        count: 0,
        tBase: 0,
        tMid: 0,
        tTip: 0,
        lenMul: 1,
        wMul: 1,
        shadow: 0,
      });
    }

    let totalBlades = 0;
    const contrast = p.rootTipContrast / 100;
    const aoFactor = p.rootAO / 100;
    const shBaseAlpha = (p.shadowOpacity / 100) * 0.42;

    for (let s = 0; s < numSlices; s++) {
      const L = layers[s];
      const z = L.z;
      L.count = Math.max(100, Math.round(baseBladeTarget * (L.w / totalWeight)));
      totalBlades += L.count;

      const layerBaseT = Math.max(0.02, z * (0.62 + (1 - aoFactor) * 0.25) - aoFactor * 0.14);
      const span = 0.16 + contrast * 0.44;
      L.tBase = Math.max(0.02, layerBaseT);
      L.tMid = Math.min(0.96, L.tBase + span * 0.52);
      L.tTip = Math.min(1.0, L.tBase + span);
      L.lenMul = 0.78 + z * 0.32;
      L.wMul = 1.18 - z * 0.44;
      L.shadow = s === 0 ? 0 : shBaseAlpha * (0.45 + Math.sin(z * Math.PI) * 0.55);
    }

    onStart?.(totalBlades);

    const rand = createPRNG(seed + 9001);
    const scaleFactor = (res / 1024) * p.grassScale;
    const shadowRad = ((p.sunAngle + 180) * Math.PI) / 180;
    const sunShX = Math.cos(shadowRad);
    const sunShY = Math.sin(shadowRad);
    const elevTan = Math.tan((p.sunElevation * Math.PI) / 180);
    const shadowScale = (1 / Math.max(0.25, elevTan)) * p.shadowLength * 0.52;

    const windRad = (p.windDir * Math.PI) / 180;
    const windStr = p.windStrength / 100;
    const flowStr = p.organicFlow / 100;
    const flowFreq = Math.max(1, Math.round(3 * p.flowScale));
    const chaos = p.dirChaos / 100;
    const splay = p.radialSplay / 100;
    const tuftProb = p.tuftClustering / 100;
    const tuftRadMax = tufts.cellW * 0.58 * p.tuftSpread;
    const bareAmt = p.bareSoil / 100;
    const macroAmt = p.macroShade / 100;

    const upright = p.uprightness / 100;
    const lenBase = 16.5 * p.bladeLength * scaleFactor;
    const lenVar = p.lengthVar / 100;
    const widthBase = 1.05 * p.bladeWidth * scaleFactor;
    const tipTaper = p.tipTaper / 100;
    const curvBase = (p.bladeCurvature / 100) * 0.85;
    const sBendBase = (p.bladeSBend / 100) * 0.55;

    const dryProb = p.dryStrawMix / 100;
    const emProb = dryProb + p.emeraldMix / 100;
    const cloverProb = (p.cloverFlecks / 100) * 0.012;

    const wrapMargin = Math.min(
      res * 0.45,
      lenBase * (1 + lenVar * 0.8) * (1.4 + shadowScale) + widthBase * 3
    );
    const PI2 = Math.PI * 2;
    const invRes = 1 / res;

    let layerIdx = 0;
    let bladeInLayer = 0;
    let renderedBlades = 0;

    const renderSliceChunk = () => {
      if (cancelled) return;

      const frameStart = performance.now();
      const TIME_BUDGET_MS = 14;

      while (layerIdx < numSlices) {
        const L = layers[layerIdx];
        const isUpperLayer = L.z > 0.72;

        while (bladeInLayer < L.count) {
          const batchEnd = Math.min(bladeInLayer + 250, L.count);
          for (let i = bladeInLayer; i < batchEnd; i++) {
            let x: number, y: number, azimuth: number, localScale: number, localTint: number;

            if (rand() < tuftProb) {
              const ti = (rand() * tufts.count) | 0;
              const cx = tufts.tuftX[ti];
              const cy = tufts.tuftY[ti];
              const rAng = rand() * PI2;
              const rDist = Math.sqrt(rand()) * tuftRadMax;
              x = cx + Math.cos(rAng) * rDist;
              y = cy + Math.sin(rAng) * rDist;
              if (tile) {
                x = ((x % res) + res) % res;
                y = ((y % res) + res) % res;
              }
              azimuth = rAng * splay + rand() * PI2 * (1 - splay) + (rand() - 0.5) * 1.4 * chaos;
              localScale = tufts.tuftScale[ti];
              localTint = tufts.tuftTint[ti];
            } else {
              x = rand() * res;
              y = rand() * res;
              azimuth = rand() * PI2;
              localScale = 0.88 + rand() * 0.24;
              localTint = (rand() - 0.5) * 0.45;
            }

            const u = x * invRes;
            const v = y * invRes;

            if (bareAmt > 0.001) {
              const patch = noise.fbm(u, v, 5, 3, tile);
              if (patch > 1.0 - bareAmt * 0.86) continue;
            }

            if (flowStr > 0.001) {
              const fAng = noise.fbm(u, v, flowFreq, 2, tile) * PI2 * 2.0;
              azimuth = azimuth * (1 - flowStr) + fAng * flowStr;
            }

            if (windStr > 0.001) {
              const diff = Math.atan2(Math.sin(windRad - azimuth), Math.cos(windRad - azimuth));
              azimuth += diff * windStr * (1 - chaos * 0.35);
            }

            const isSteep = rand() < 0.18 + upright * 0.45;
            let inclDeg: number;
            if (isSteep) {
              inclDeg = 7 + rand() * (18 + (1 - upright) * 20);
            } else {
              inclDeg = 22 + rand() * (56 - upright * 26);
            }
            inclDeg = Math.min(82, inclDeg + windStr * 24);
            const inclRad = (inclDeg * Math.PI) / 180;

            const len3D = lenBase * (1 + (rand() - 0.5) * 1.3 * lenVar) * L.lenMul * localScale;
            const projLen = Math.max(1.2, len3D * Math.sin(inclRad));
            const tipHeightZ = len3D * Math.cos(inclRad);
            const halfW = widthBase * (0.68 + rand() * 0.64) * L.wMul;

            const curveAmt = (rand() - 0.5) * 2 * curvBase * (isSteep ? 0.45 : 1.0);
            const sBendAmt = (rand() - 0.5) * 2 * sBendBase;

            const vr = rand();
            const variant = vr < dryProb ? 2 : vr < emProb ? 1 : 0;
            const warmth = localTint + (rand() - 0.5) * 0.8;

            let macroMul = 1.0;
            if (macroAmt > 0.001) {
              const mVal = noise.fbm(u + 0.37, v + 0.19, 3, 2, tile);
              macroMul = 1.0 - macroAmt * 0.52 * (1.0 - mVal);
            }

            const jit = (rand() - 0.5) * 0.08;
            const colBase = sampleBladeColor(L.tBase + jit * 0.5, warmth, variant, p, macroMul, false);
            const colMid = sampleBladeColor(L.tMid + jit, warmth, variant, p, macroMul, false);
            const colTip = sampleBladeColor(
              L.tTip + jit + (isSteep ? 0.03 : 0),
              warmth + 0.08,
              variant,
              p,
              macroMul,
              isUpperLayer && rand() < 0.35
            );

            const cosA = Math.cos(azimuth);
            const sinA = Math.sin(azimuth);
            const perpX = -sinA;
            const perpY = cosA;
            const shLen = tipHeightZ * shadowScale;

            if (!tile) {
              drawBladeAt(
                ctx,
                x,
                y,
                cosA,
                sinA,
                perpX,
                perpY,
                projLen,
                halfW,
                curveAmt,
                sBendAmt,
                tipTaper,
                colBase,
                colMid,
                colTip,
                L.shadow,
                shLen,
                sunShX,
                sunShY
              );
            } else {
              const nearL = x < wrapMargin;
              const nearR = x > res - wrapMargin;
              const nearT = y < wrapMargin;
              const nearB = y > res - wrapMargin;

              drawBladeAt(
                ctx,
                x,
                y,
                cosA,
                sinA,
                perpX,
                perpY,
                projLen,
                halfW,
                curveAmt,
                sBendAmt,
                tipTaper,
                colBase,
                colMid,
                colTip,
                L.shadow,
                shLen,
                sunShX,
                sunShY
              );

              if (nearL || nearR || nearT || nearB) {
                const dxs = [0];
                const dys = [0];
                if (nearL) dxs.push(res);
                if (nearR) dxs.push(-res);
                if (nearT) dys.push(res);
                if (nearB) dys.push(-res);
                for (let a = 0; a < dxs.length; a++) {
                  for (let b = 0; b < dys.length; b++) {
                    if (a === 0 && b === 0) continue;
                    drawBladeAt(
                      ctx,
                      x + dxs[a],
                      y + dys[b],
                      cosA,
                      sinA,
                      perpX,
                      perpY,
                      projLen,
                      halfW,
                      curveAmt,
                      sBendAmt,
                      tipTaper,
                      colBase,
                      colMid,
                      colTip,
                      L.shadow,
                      shLen,
                      sunShX,
                      sunShY
                    );
                  }
                }
              }
            }

            if (isUpperLayer && cloverProb > 0 && rand() < cloverProb) {
              const cr = (2.2 + rand() * 2.2) * scaleFactor;
              const cAng = rand() * PI2;
              const isFlower = rand() < 0.14;
              const cCol = isFlower
                ? 'rgba(232, 236, 206, 0.85)'
                : sampleBladeColor(0.76, -0.25, 1, p, macroMul, false);
              drawCloverAt(ctx, x, y, cr, cAng, cCol);
              if (tile && (x < cr * 3 || x > res - cr * 3 || y < cr * 3 || y > res - cr * 3)) {
                const dxs = x < cr * 3 ? [0, res] : x > res - cr * 3 ? [0, -res] : [0];
                const dys = y < cr * 3 ? [0, res] : y > res - cr * 3 ? [0, -res] : [0];
                for (let a = 0; a < dxs.length; a++) {
                  for (let b = 0; b < dys.length; b++) {
                    if (a === 0 && b === 0) continue;
                    drawCloverAt(ctx, x + dxs[a], y + dys[b], cr, cAng, cCol);
                  }
                }
              }
            }
          }

          renderedBlades += batchEnd - bladeInLayer;
          bladeInLayer = batchEnd;

          if (performance.now() - frameStart >= TIME_BUDGET_MS) {
            break;
          }
        }

        if (bladeInLayer >= L.count) {
          layerIdx++;
          bladeInLayer = 0;
        } else {
          break;
        }
      }

      const pct = Math.min(99, Math.round((renderedBlades / totalBlades) * 100));
      onProgress?.({
        label: `Layer ${Math.min(layerIdx + 1, numSlices)}/${numSlices}`,
        pct,
        renderedBlades,
        totalBlades,
      });

      if (layerIdx < numSlices) {
        rafId = requestAnimationFrame(renderSliceChunk);
      } else {
        const elapsed = (performance.now() - tStart) / 1000;
        onProgress?.({
          label: `Done (${elapsed.toFixed(2)}s)`,
          pct: 100,
          renderedBlades,
          totalBlades,
        });
        onComplete?.(elapsed, renderedBlades);
      }
    };

    rafId = requestAnimationFrame(renderSliceChunk);
  });

  return {
    cancel: () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
    },
  };
}
