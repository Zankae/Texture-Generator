import type {
  GrassParams,
  LayerDirtyScope,
  TextureResolution,
  TileGridSize,
} from './schema';

export interface RenderProgress {
  label: string;
  pct: number;
  renderedBlades: number;
  totalBlades: number;
}

export interface RenderHandle {
  cancel: () => void;
}

export interface RenderViewOptions {
  tileGrid: TileGridSize;
  showSeams: boolean;
}

export interface IncrementalRenderOptions {
  scope: LayerDirtyScope | 'all';
  params: GrassParams;
  resolution: TextureResolution;
  /** Optional internal render resolution override (e.g. 1536 while scrubbing 4K grass) */
  workResolution?: number;
  seed: number;
  tile: boolean;
  view: RenderViewOptions;
  onProgress?: (progress: RenderProgress) => void;
  onComplete?: (elapsedMs: number, totalBlades: number) => void;
}

// =========================================================================
// SHARED GLSL ES 3.00 NOISE & HASH LIBRARY (Deterministic & Seamlessly Periodic)
// =========================================================================
const GLSL_NOISE_LIB = /* glsl */ `
uint pcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

float hashToFloat(uint h) {
  return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float randFrom(uint a, uint b, uint seed) {
  uint h = pcgHash(a ^ pcgHash(b + seed * 1664525u + 1013904223u));
  return hashToFloat(h);
}

vec2 grad2D(ivec2 cell, int period, uint seed) {
  int cx = cell.x;
  int cy = cell.y;
  if (period > 0) {
    cx = ((cx % period) + period) % period;
    cy = ((cy % period) + period) % period;
  }
  uint h = pcgHash(uint(cx) * 374761393u + uint(cy) * 668265263u + seed * 2246822519u);
  uint idx = h & 7u;
  if (idx == 0u) return vec2( 1.0,  1.0);
  if (idx == 1u) return vec2(-1.0,  1.0);
  if (idx == 2u) return vec2( 1.0, -1.0);
  if (idx == 3u) return vec2(-1.0, -1.0);
  if (idx == 4u) return vec2( 1.0,  0.0);
  if (idx == 5u) return vec2(-1.0,  0.0);
  if (idx == 6u) return vec2( 0.0,  1.0);
  return vec2( 0.0, -1.0);
}

float fade5(float t) {
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

float periodicGradNoise(vec2 p, int period, uint seed) {
  vec2 fl = floor(p);
  ivec2 i = ivec2(fl);
  vec2 f = p - fl;
  vec2 u = vec2(fade5(f.x), fade5(f.y));

  float n00 = dot(grad2D(i + ivec2(0, 0), period, seed), f - vec2(0.0, 0.0));
  float n10 = dot(grad2D(i + ivec2(1, 0), period, seed), f - vec2(1.0, 0.0));
  float n01 = dot(grad2D(i + ivec2(0, 1), period, seed), f - vec2(0.0, 1.0));
  float n11 = dot(grad2D(i + ivec2(1, 1), period, seed), f - vec2(1.0, 1.0));

  return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

float fbm2(vec2 uv, float baseFreq, int octaves, bool periodic, uint seed) {
  float val = 0.0;
  float amp = 0.5;
  int freq = max(1, int(round(baseFreq)));
  float norm = 0.0;
  for (int o = 0; o < 4; o++) {
    if (o >= octaves) break;
    val += amp * periodicGradNoise(uv * float(freq), periodic ? freq : 0, seed + uint(o) * 97u);
    norm += amp;
    amp *= 0.5;
    freq *= 2;
  }
  return clamp((val / max(0.0001, norm)) * 0.5 + 0.5, 0.0, 1.0);
}
`;

// =========================================================================
// FULLSCREEN TRIANGLE VERTEX SHADER (Zero VBO)
// =========================================================================
const FULLSCREEN_VS = /* glsl */ `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 pos = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

// =========================================================================
// PASS 1: TERRAIN HEIGHTMAP + BALANCED NORMALS + BARE SOIL MASK (512×512)
// Two distinct smooth bump layers (Large level changes + Small organic bumps)
// with crossfaded integer periods for 100% seamlessness and zero folding!
// =========================================================================
const TERRAIN_FS = /* glsl */ `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;

uniform uint uSeed;
uniform bool uTile;
uniform float uLargeRelief;
uniform float uLargeScale;
uniform float uSmallRelief;
uniform float uSmallScale;
uniform float uMicro;

${GLSL_NOISE_LIB}

// Smoothly crossfades adjacent integer periods so fractional Scale sliders transition
// fluidly while staying 100% mathematically seamless when uTile=true
float smoothPeriodicNoise(vec2 uv, float freq, int octaves, float persistence, bool periodic, uint seed) {
  float f0 = max(1.0, floor(freq));
  float f1 = f0 + 1.0;
  float t = clamp(freq - f0, 0.0, 1.0);
  float blend = t * t * (3.0 - 2.0 * t);

  float v0 = 0.0;
  float v1 = 0.0;
  float amp = 1.0;
  float norm = 0.0;
  int i0 = int(f0);
  int i1 = int(f1);

  for (int o = 0; o < 3; o++) {
    if (o >= octaves) break;
    v0 += amp * periodicGradNoise(uv * float(i0), periodic ? i0 : 0, seed + uint(o) * 97u);
    if (blend > 0.001) {
      v1 += amp * periodicGradNoise(uv * float(i1), periodic ? i1 : 0, seed + uint(o) * 97u);
    }
    norm += amp;
    amp *= persistence;
    i0 *= 2;
    i1 *= 2;
  }

  float mixed = mix(v0, v1, blend) / max(0.0001, norm);
  return clamp(mixed * 1.35, -1.0, 1.0);
}

// Returns vec3(largeH, smallH, microH) each cleanly centered around 0.0 in [-1, +1]
vec3 evalTerrainLayers(vec2 uv, float largeFreq, float smallFreq) {
  float largeH = 0.0;
  if (uLargeRelief > 0.001) {
    // Broad, smooth level changes (low persistence so it rolls gently rather than waving)
    largeH = smoothPeriodicNoise(uv, largeFreq, 2, 0.25, uTile, uSeed + 503u);
  }

  float smallH = 0.0;
  if (uSmallRelief > 0.001) {
    // Fine-tuned smaller organic bumps & ground undulations (no ridged folding, safe below Nyquist)
    smallH = smoothPeriodicNoise(uv + vec2(0.31, 0.67), smallFreq, 2, 0.38, uTile, uSeed + 911u);
  }

  float microH = 0.0;
  if (uMicro > 0.001) {
    // Tactile micro surface roughness at fixed safe non-aliasing frequency
    microH = smoothPeriodicNoise(uv + vec2(0.13, 0.53), 22.0, 2, 0.42, uTile, uSeed + 1423u);
  }

  return vec3(largeH, smallH, microH);
}

void main() {
  // Higher Scale = bigger physical bumps (lower frequency per tile), clamped well below Nyquist
  float largeFreq = clamp(3.0 / max(0.4, uLargeScale), 1.0, 5.0);
  float smallFreq = clamp(9.0 / max(0.4, uSmallScale), 3.0, 15.0);

  vec3 c = evalTerrainLayers(vUv, largeFreq, smallFreq);

  float h = clamp(
    0.5
      + c.x * uLargeRelief * 0.34
      + c.y * uSmallRelief * 0.20
      + c.z * uMicro * 0.08,
    0.0,
    1.0
  );

  float eps = 1.0 / 512.0;
  vec2 uvL = uTile ? fract(vUv - vec2(eps, 0.0)) : clamp(vUv - vec2(eps, 0.0), 0.0, 1.0);
  vec2 uvR = uTile ? fract(vUv + vec2(eps, 0.0)) : clamp(vUv + vec2(eps, 0.0), 0.0, 1.0);
  vec2 uvD = uTile ? fract(vUv - vec2(0.0, eps)) : clamp(vUv - vec2(0.0, eps), 0.0, 1.0);
  vec2 uvU = uTile ? fract(vUv + vec2(0.0, eps)) : clamp(vUv + vec2(0.0, eps), 0.0, 1.0);

  vec3 lL = evalTerrainLayers(uvL, largeFreq, smallFreq);
  vec3 lR = evalTerrainLayers(uvR, largeFreq, smallFreq);
  vec3 lD = evalTerrainLayers(uvD, largeFreq, smallFreq);
  vec3 lU = evalTerrainLayers(uvU, largeFreq, smallFreq);

  vec3 dx = (lR - lL) * 256.0; // true d(layer)/du
  vec3 dy = (lU - lD) * 256.0; // true d(layer)/dv

  // Frequency-balanced normal weights so sliding Scale never blows out or folds slopes
  float wLarge = (uLargeRelief * 0.28) / (0.65 + largeFreq * 0.35);
  float wSmall = (uSmallRelief * 0.24) / (0.55 + smallFreq * 0.38);
  float wMicro = (uMicro * 0.14) / (0.55 + 22.0 * 0.38);

  float dhdx = dx.x * wLarge + dx.y * wSmall + dx.z * wMicro;
  float dhdy = dy.x * wLarge + dy.y * wSmall + dy.z * wMicro;

  // Soft-saturate extreme slopes so normals stay smooth and never invert/fold
  float slopeLen = length(vec2(dhdx, dhdy));
  if (slopeLen > 0.0001) {
    float softLen = (1.6 * slopeLen) / (1.6 + slopeLen);
    float scaleBack = softLen / slopeLen;
    dhdx *= scaleBack;
    dhdy *= scaleBack;
  }

  float invLen = inversesqrt(dhdx * dhdx + dhdy * dhdy + 1.0);
  float nx = -dhdx * invLen;
  float ny = -dhdy * invLen;

  float bareNoise = fbm2(vUv, 5.0, 3, uTile, uSeed + 709u);

  outColor = vec4(h, nx * 0.5 + 0.5, ny * 0.5 + 0.5, bareNoise);
}
`;

// =========================================================================
// PASS 2: GROUND / SOIL / PEBBLES / CREVICE DAMPNESS / HILL-SHADING
// =========================================================================
const GROUND_FS = /* glsl */ `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uTerrain;
uniform uint uSeed;
uniform bool uTile;
uniform float uSoilBri;
uniform float uSoilWarmth;
uniform float uSoilGrit;
uniform float uSoilMoisture;
uniform float uBareAmt;
uniform float uReliefAmt;
uniform float uTerrainShadow;
uniform vec3 uSunDir;

${GLSL_NOISE_LIB}

void main() {
  // Crisp tile-safe micro grain & pebble hash on a 1024-cell grid (consistent across resolutions)
  float gritGrid = 1024.0;
  vec2 gCoord = floor(vUv * gritGrid);
  if (uTile) gCoord = mod(gCoord, gritGrid);
  float grain = randFrom(uint(gCoord.x), uint(gCoord.y), uSeed + 101u);

  // Secondary coarser pebble layer for realism at 4K zoom
  vec2 pCoord = floor(vUv * 384.0);
  if (uTile) pCoord = mod(pCoord, 384.0);
  float pebble = randFrom(uint(pCoord.x), uint(pCoord.y), uSeed + 233u);

  float g2 = grain * grain;
  float gritPulse = 1.0;
  if (uSoilGrit > 0.01) {
    if (grain > 0.962 || pebble > 0.985) gritPulse = 1.52;
    else if (grain < 0.06) gritPulse = 0.54;
  }

  float soilBri = 0.35 + uSoilBri * 1.65;
  vec3 col = vec3(
    (15.0 + g2 * 16.0 * (0.4 + uSoilGrit)) * soilBri,
    (20.0 + g2 * 16.0 * (0.4 + uSoilGrit)) * soilBri,
    ( 9.0 + g2 *  9.0 * (0.4 + uSoilGrit)) * soilBri
  );

  // Clay warmth shift
  col.r += uSoilWarmth * 20.0 * soilBri;
  col.g += uSoilWarmth *  5.0 * soilBri;
  col.b -= uSoilWarmth *  8.0 * soilBri;

  vec4 tData = texture(uTerrain, vUv);
  float h = tData.r;
  float nx = tData.g * 2.0 - 1.0;
  float ny = tData.b * 2.0 - 1.0;
  float bareNoise = tData.a;

  // Bare exposed soil patches
  if (uBareAmt > 0.001) {
    float thresh = 1.0 - uBareAmt * 0.92;
    if (bareNoise > thresh) {
      float m = clamp((bareNoise - thresh) / 0.14, 0.0, 1.0);
      vec3 dirt = vec3(
        (54.0 + uSoilWarmth * 26.0 + grain * 28.0 * (0.4 + uSoilGrit)) * soilBri,
        (39.0 + uSoilWarmth *  9.0 + grain * 20.0 * (0.4 + uSoilGrit)) * soilBri,
        (24.0 - uSoilWarmth *  9.0 + grain * 14.0 * (0.4 + uSoilGrit)) * soilBri
      );
      col = mix(col, dirt, m);
    }
  }

  // Grit & pebbles modulation
  if (uSoilGrit > 0.01) {
    col *= 1.0 + (gritPulse - 1.0) * uSoilGrit;
  }

  // Terrain hill-shading & crevice dampness
  float nz = sqrt(max(0.01, 1.0 - nx * nx - ny * ny));
  float ndotl = nx * uSunDir.x + ny * uSunDir.y + nz * uSunDir.z;
  float slopeShade = 1.0 + (ndotl - uSunDir.z) * (1.45 * uTerrainShadow + 0.35 * uReliefAmt);
  float creviceAO = 1.0 - (1.0 - h) * (0.48 * uTerrainShadow * uReliefAmt + 0.38 * uSoilMoisture);
  float terrainMul = clamp(slopeShade * creviceAO, 0.24, 1.65);

  col *= terrainMul;
  outColor = vec4(clamp(col / 255.0, vec3(2.0 / 255.0), vec3(1.0)), 1.0);
}
`;

// =========================================================================
// PASS 3: GPU INSTANCED 3D GRASS BLADES (33 Verts/Instance, Zero VBO!)
// =========================================================================
const GRASS_VS = /* glsl */ `#version 300 es
precision highp float;

uniform sampler2D uTerrain;
uniform uint uSeed;
uniform uint uInstanceOffset;
uniform uint uSliceIndex;
uniform bool uTile;
uniform float uWrapMargin;

// Slice uniforms
uniform float uSliceZ;
uniform float uTBase;
uniform float uTMid;
uniform float uTTip;
uniform float uLenMul;
uniform float uWMul;
uniform float uShadowAlpha;
uniform bool uIsUpperLayer;

// Turf & geometry uniforms
uniform float uTuftCells;
uniform float uTuftProb;
uniform float uTuftRadMax;
uniform float uBareAmt;
uniform float uSplay;
uniform float uChaos;
uniform float uWindStr;
uniform float uWindRad;
uniform float uFlowStr;
uniform float uFlowFreq;
uniform float uUpright;
uniform float uLenBase;
uniform float uLenVar;
uniform float uWidthBase;
uniform float uTipTaper;
uniform float uCurvBase;
uniform float uSBendBase;

// Color & lighting uniforms (neutral pre-composite palette)
uniform float uColorVar;
uniform float uDryProb;
uniform float uEmProb;
uniform float uTipSpecular;
uniform vec3 uSunDir;
uniform vec2 uSunShadowDir;
uniform float uShadowScale;
uniform float uTerrainShadow;
uniform float uHeightCoupling;
uniform bool uUseTerrain;

out vec4 vColor;
out float vAcross;
out float vIsShadow;

${GLSL_NOISE_LIB}

vec3 sampleBasePalette(float t) {
  t = clamp(t, 0.0, 1.0);
  if (t < 0.16) return mix(vec3(10.0, 19.0, 5.0), vec3(22.0, 37.0, 10.0), t / 0.16);
  if (t < 0.32) return mix(vec3(22.0, 37.0, 10.0), vec3(35.0, 57.0, 15.0), (t - 0.16) / 0.16);
  if (t < 0.48) return mix(vec3(35.0, 57.0, 15.0), vec3(51.0, 80.0, 21.0), (t - 0.32) / 0.16);
  if (t < 0.64) return mix(vec3(51.0, 80.0, 21.0), vec3(68.0, 102.0, 28.0), (t - 0.48) / 0.16);
  if (t < 0.78) return mix(vec3(68.0, 102.0, 28.0), vec3(87.0, 124.0, 37.0), (t - 0.64) / 0.14);
  if (t < 0.90) return mix(vec3(87.0, 124.0, 37.0), vec3(112.0, 147.0, 49.0), (t - 0.78) / 0.12);
  return mix(vec3(112.0, 147.0, 49.0), vec3(142.0, 174.0, 70.0), (t - 0.90) / 0.10);
}

vec3 evalNeutralBladeColor(float t, float warmth, int variant, float shadeMul, bool isTipSpec) {
  vec3 c = sampleBasePalette(t);
  c.r += warmth * 15.0 * uColorVar;
  c.g += warmth *  8.0 * uColorVar;
  c.b -= warmth *  5.0 * uColorVar;

  if (variant == 1) {
    c += vec3(-14.0, 6.0, 11.0);
  } else if (variant == 2) {
    vec3 dry = vec3(122.0 + t * 44.0, 116.0 + t * 36.0, 54.0 + t * 20.0);
    c = mix(c, dry, 0.75);
  }

  c *= shadeMul;

  if (isTipSpec && uTipSpecular > 0.0) {
    float sp = uTipSpecular * 38.0;
    c += vec3(sp * 0.92, sp * 1.0, sp * 0.65);
  }

  return clamp(c / 255.0, vec3(0.015), vec3(1.0));
}

vec2 getWrapOffset(uint idx) {
  if (idx == 0u) return vec2( 0.0,  0.0);
  if (idx == 1u) return vec2( 1.0,  0.0);
  if (idx == 2u) return vec2(-1.0,  0.0);
  if (idx == 3u) return vec2( 0.0,  1.0);
  if (idx == 4u) return vec2( 0.0, -1.0);
  if (idx == 5u) return vec2( 1.0,  1.0);
  if (idx == 6u) return vec2(-1.0,  1.0);
  if (idx == 7u) return vec2( 1.0, -1.0);
  return vec2(-1.0, -1.0);
}

void main() {
  vColor = vec4(0.0);
  vAcross = 0.0;
  vIsShadow = 0.0;

  int vid = gl_VertexID;
  bool isShadow = vid < 15;

  // Immediate vertex cull for shadowless slices
  if (isShadow && uShadowAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vIsShadow = 1.0;
    return;
  }

  // Interleave all 9 toroidal wrap copies at the EXACT same painter-order rank per blade
  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint bladeId = (rawInst / wrapCount) + uInstanceOffset;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
  vec2 wrapOffset = getWrapOffset(wrapIdx);

  uint baseHash = pcgHash(bladeId * 1664525u + uSliceIndex * 1013904223u + uSeed * 747796405u);

  // Fast deterministic PRNG stream for this blade
  uint h1 = pcgHash(baseHash + 1u);
  uint h2 = pcgHash(baseHash + 2u);
  uint h3 = pcgHash(baseHash + 3u);
  uint h4 = pcgHash(baseHash + 4u);
  uint h5 = pcgHash(baseHash + 5u);
  uint h6 = pcgHash(baseHash + 6u);
  uint h7 = pcgHash(baseHash + 7u);

  float rTuft = hashToFloat(h1);
  float rPosA = hashToFloat(h2);
  float rPosB = hashToFloat(h3);
  float rAngA = hashToFloat(h4);
  float rAngB = hashToFloat(h5);

  const float PI2 = 6.28318530718;
  vec2 pos;
  float azimuth;
  float localScale;
  float localTint;

  if (rTuft < uTuftProb) {
    float totalCells = uTuftCells * uTuftCells;
    uint ti = uint(floor(rPosA * totalCells));
    uint cellsU = uint(uTuftCells);
    uint gx = ti % cellsU;
    uint gy = ti / cellsU;
    uint th0 = pcgHash(gx * 374761393u + gy * 668265263u + (uSeed + 307u) * 2246822519u);
    uint th1 = pcgHash(th0 + 17u);
    uint th2 = pcgHash(th0 + 31u);
    uint th3 = pcgHash(th0 + 53u);

    vec2 tuftCenter = (vec2(float(gx), float(gy)) + vec2(0.08 + hashToFloat(th0) * 0.84, 0.08 + hashToFloat(th1) * 0.84)) / uTuftCells;
    float rAng = rAngA * PI2;
    float rDist = sqrt(rPosB) * uTuftRadMax;
    pos = tuftCenter + vec2(cos(rAng), sin(rAng)) * rDist;
    if (uTile) {
      pos = fract(pos);
      if (pos.x >= 1.0) pos.x = 0.0;
      if (pos.y >= 1.0) pos.y = 0.0;
    }

    azimuth = rAng * uSplay + rAngB * PI2 * (1.0 - uSplay) + (hashToFloat(h6) - 0.5) * 1.4 * uChaos;
    localScale = 0.86 + hashToFloat(th2) * 0.28;
    localTint = (hashToFloat(th3) - 0.5) * 0.55;
  } else {
    pos = vec2(rPosA, rPosB);
    azimuth = rAngA * PI2;
    localScale = 0.88 + rAngB * 0.24;
    localTint = (hashToFloat(h6) - 0.5) * 0.45;
  }

  // Early edge-wrap cull: skip non-border wrap copies in 2 GPU cycles!
  if (wrapOffset.x > 0.5 && pos.x > uWrapMargin) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  if (wrapOffset.x < -0.5 && pos.x < 1.0 - uWrapMargin) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  if (wrapOffset.y > 0.5 && pos.y > uWrapMargin) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  if (wrapOffset.y < -0.5 && pos.y < 1.0 - uWrapMargin) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  // Sample terrain heightmap + surface normal + bare soil mask in 1 GPU tap
  vec4 tData = texture(uTerrain, pos);
  if (uBareAmt > 0.001 && tData.a > 1.0 - uBareAmt * 0.86) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  // Organic swirl flow (shortest-arc seamless periodic angular blend)
  if (uFlowStr > 0.001) {
    float fAng = fbm2(pos, uFlowFreq, 2, uTile, uSeed + 503u) * PI2 * 2.0;
    float fDiff = atan(sin(fAng - azimuth), cos(fAng - azimuth));
    azimuth += fDiff * uFlowStr;
  }

  // Wind lean
  if (uWindStr > 0.001) {
    float diff = atan(sin(uWindRad - azimuth), cos(uWindRad - azimuth));
    azimuth += diff * uWindStr * (1.0 - uChaos * 0.35);
  }

  // Terrain heightmap → grass blade coupling
  float terrainShadeMul = 1.0;
  float terrainHeightScale = 1.0;
  float terrainTiltBoost = 0.0;
  float terrainShMul = 1.0;

  if (uUseTerrain && uHeightCoupling > 0.005) {
    float h = tData.r;
    float nx = tData.g * 2.0 - 1.0;
    float ny = tData.b * 2.0 - 1.0;
    float nz = sqrt(max(0.01, 1.0 - nx * nx - ny * ny));
    float ndotl = nx * uSunDir.x + ny * uSunDir.y + nz * uSunDir.z;

    float slopeLight = 1.0 + (ndotl - uSunDir.z) * 1.35 * uTerrainShadow * uHeightCoupling;
    float creviceShade = 1.0 + (h - 0.5) * (0.68 * uTerrainShadow * uHeightCoupling * (1.25 - uSliceZ * 0.55));
    terrainShadeMul = clamp(slopeLight * creviceShade, 0.32, 1.48);

    float slopeMag = length(vec2(nx, ny));
    if (slopeMag > 0.04) {
      float slopeAng = atan(ny, nx);
      float sDiff = atan(sin(slopeAng - azimuth), cos(slopeAng - azimuth));
      azimuth += sDiff * min(0.65, slopeMag * 1.15 * uHeightCoupling);
      terrainTiltBoost = slopeMag * 18.0 * uHeightCoupling;
    }

    terrainHeightScale = 1.0 + (h - 0.5) * 0.34 * uHeightCoupling;
    terrainShMul = clamp(1.0 - (ndotl - uSunDir.z) * 0.65 * uHeightCoupling, 0.65, 1.55);
  }

  // More deterministic random values for shape & color
  uint h8  = pcgHash(baseHash + 8u);
  uint h9  = pcgHash(baseHash + 9u);
  uint h10 = pcgHash(baseHash + 10u);
  uint h11 = pcgHash(baseHash + 11u);
  uint h12 = pcgHash(baseHash + 12u);
  uint h13 = pcgHash(baseHash + 13u);
  uint h14 = pcgHash(baseHash + 14u);
  uint h15 = pcgHash(baseHash + 15u);

  bool isSteep = hashToFloat(h7) < (0.18 + uUpright * 0.45);
  float inclDeg = isSteep
    ? (7.0 + hashToFloat(h8) * (18.0 + (1.0 - uUpright) * 20.0))
    : (22.0 + hashToFloat(h8) * (56.0 - uUpright * 26.0));
  inclDeg = min(82.0, inclDeg + uWindStr * 24.0 + terrainTiltBoost);
  float inclRad = inclDeg * 0.01745329252;

  float len3D = uLenBase * (1.0 + (hashToFloat(h9) - 0.5) * 1.3 * uLenVar) * uLenMul * localScale * terrainHeightScale;
  float projLen = max(0.0011, len3D * sin(inclRad));
  float tipHeightZ = len3D * cos(inclRad);
  float halfW = uWidthBase * (0.68 + hashToFloat(h10) * 0.64) * uWMul;

  float curveAmt = (hashToFloat(h11) - 0.5) * 2.0 * uCurvBase * (isSteep ? 0.45 : 1.0);
  float sBendAmt = (hashToFloat(h12) - 0.5) * 2.0 * uSBendBase;

  vec2 dir = vec2(cos(azimuth), sin(azimuth));
  vec2 perp = vec2(-dir.y, dir.x);
  vec2 root = pos + wrapOffset;

  float bend = projLen * curveAmt;
  float wave = projLen * sBendAmt;

  vec2 p0 = root;
  vec2 p1 = root + dir * (projLen * 0.35) + perp * (bend * 0.24 + wave * 0.55);
  vec2 p2 = root + dir * (projLen * 0.70) + perp * (bend * 0.62 - wave * 0.45);
  vec2 p3 = root + dir * projLen + perp * (bend + wave * 0.15);

  vec2 finalPos;

  if (isShadow) {
    float shLen = tipHeightZ * uShadowScale * terrainShMul;
    vec2 s0 = p0 + uSunShadowDir * (shLen * 0.08);
    vec2 s1 = p1 + uSunShadowDir * (shLen * 0.38);
    vec2 s2 = p2 + uSunShadowDir * (shLen * 0.72);
    vec2 s3 = p3 + uSunShadowDir * shLen;

    float sw = halfW * 1.12;
    vec2 sl0 = s0 + perp * sw;
    vec2 sr0 = s0 - perp * sw;
    vec2 sl1 = s1 + perp * (sw * 0.75);
    vec2 sr1 = s1 - perp * (sw * 0.75);
    vec2 sl2 = s2 + perp * (sw * 0.42);
    vec2 sr2 = s2 - perp * (sw * 0.42);

    // 5 triangles (15 vertices) for soft blade shadow
    if      (vid == 0)  { finalPos = sl0; vAcross =  1.0; }
    else if (vid == 1)  { finalPos = sl1; vAcross =  1.0; }
    else if (vid == 2)  { finalPos = sr1; vAcross = -1.0; }
    else if (vid == 3)  { finalPos = sl0; vAcross =  1.0; }
    else if (vid == 4)  { finalPos = sr1; vAcross = -1.0; }
    else if (vid == 5)  { finalPos = sr0; vAcross = -1.0; }
    else if (vid == 6)  { finalPos = sl1; vAcross =  1.0; }
    else if (vid == 7)  { finalPos = sl2; vAcross =  1.0; }
    else if (vid == 8)  { finalPos = sr2; vAcross = -1.0; }
    else if (vid == 9)  { finalPos = sl1; vAcross =  1.0; }
    else if (vid == 10) { finalPos = sr2; vAcross = -1.0; }
    else if (vid == 11) { finalPos = sr1; vAcross = -1.0; }
    else if (vid == 12) { finalPos = sl2; vAcross =  1.0; }
    else if (vid == 13) { finalPos = s3;  vAcross =  0.0; }
    else                { finalPos = sr2; vAcross = -1.0; }

    vColor = vec4(5.0 / 255.0, 11.0 / 255.0, 3.0 / 255.0, uShadowAlpha);
    vIsShadow = 1.0;
  } else {
    float vr = hashToFloat(h13);
    int variant = vr < uDryProb ? 2 : (vr < uEmProb ? 1 : 0);
    float warmth = localTint + (hashToFloat(h14) - 0.5) * 0.8;
    float jit = (hashToFloat(h15) - 0.5) * 0.08;
    bool tipSpec = uIsUpperLayer && (hashToFloat(pcgHash(baseHash + 16u)) < 0.35);

    vec3 colBase = evalNeutralBladeColor(uTBase + jit * 0.5, warmth, variant, terrainShadeMul, false);
    vec3 colMid  = evalNeutralBladeColor(uTMid  + jit, warmth, variant, terrainShadeMul, false);
    vec3 colTip  = evalNeutralBladeColor(uTTip  + jit + (isSteep ? 0.03 : 0.0), warmth + 0.08, variant, terrainShadeMul, tipSpec);

    float w0 = halfW;
    float w1 = halfW * (0.78 - uTipTaper * 0.10);
    float w2 = halfW * (0.56 - uTipTaper * 0.24);
    float w3 = halfW * (1.0 - uTipTaper) * 0.42;

    vec2 bl0 = p0 + perp * w0;
    vec2 br0 = p0 - perp * w0;
    vec2 bl1 = p1 + perp * w1;
    vec2 br1 = p1 - perp * w1;
    vec2 bl2 = p2 + perp * w2;
    vec2 br2 = p2 - perp * w2;
    vec2 bl3 = p3 + perp * w3;
    vec2 br3 = p3 - perp * w3;

    int bvid = vid - 15;
    vec3 segCol;

    // 6 triangles (18 vertices) for 3-segment curved tapered grass blade
    if      (bvid == 0)  { finalPos = bl0; vAcross =  1.0; segCol = colBase; }
    else if (bvid == 1)  { finalPos = bl1; vAcross =  1.0; segCol = colBase; }
    else if (bvid == 2)  { finalPos = br1; vAcross = -1.0; segCol = colBase; }
    else if (bvid == 3)  { finalPos = bl0; vAcross =  1.0; segCol = colBase; }
    else if (bvid == 4)  { finalPos = br1; vAcross = -1.0; segCol = colBase; }
    else if (bvid == 5)  { finalPos = br0; vAcross = -1.0; segCol = colBase; }
    else if (bvid == 6)  { finalPos = bl1; vAcross =  1.0; segCol = colMid; }
    else if (bvid == 7)  { finalPos = bl2; vAcross =  1.0; segCol = colMid; }
    else if (bvid == 8)  { finalPos = br2; vAcross = -1.0; segCol = colMid; }
    else if (bvid == 9)  { finalPos = bl1; vAcross =  1.0; segCol = colMid; }
    else if (bvid == 10) { finalPos = br2; vAcross = -1.0; segCol = colMid; }
    else if (bvid == 11) { finalPos = br1; vAcross = -1.0; segCol = colMid; }
    else if (bvid == 12) { finalPos = bl2; vAcross =  1.0; segCol = colTip; }
    else if (bvid == 13) { finalPos = bl3; vAcross =  0.3; segCol = colTip; }
    else if (bvid == 14) { finalPos = br3; vAcross = -0.3; segCol = colTip; }
    else if (bvid == 15) { finalPos = bl2; vAcross =  1.0; segCol = colTip; }
    else if (bvid == 16) { finalPos = br3; vAcross = -0.3; segCol = colTip; }
    else                 { finalPos = br2; vAcross = -1.0; segCol = colTip; }

    vColor = vec4(segCol, 1.0);
    vIsShadow = 0.0;
  }

  gl_Position = vec4(finalPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const GRASS_FS = /* glsl */ `#version 300 es
precision highp float;
in vec4 vColor;
in float vAcross;
in float vIsShadow;
out vec4 outColor;

void main() {
  float a = vColor.a;
  float fw = min(0.45, fwidth(vAcross));
  if (vIsShadow > 0.5) {
    // Soft feathered shadow edges
    float edge = 1.0 - smoothstep(0.55, 1.05, abs(vAcross));
    a *= mix(0.65, 1.0, edge);
    outColor = vec4(vColor.rgb * a, a);
  } else {
    // Crisp sub-pixel anti-aliased blade silhouette + subtle 3D central sheen
    float aa = 1.0 - smoothstep(1.0 - fw * 0.75, 1.0 + fw * 0.25, abs(vAcross));
    float midrib = 1.0 + (1.0 - abs(vAcross)) * 0.045;
    float finalA = a * aa;
    if (finalA < 0.01) discard;
    outColor = vec4(clamp(vColor.rgb * midrib, 0.0, 1.0) * finalA, finalA);
  }
}
`;

// =========================================================================
// PASS 4: DEDICATED CLOVER & WILDFLOWER FLECKS LAYER (Zero grass redraw!)
// =========================================================================
const CLOVER_VS = /* glsl */ `#version 300 es
precision highp float;

uniform sampler2D uTerrain;
uniform uint uSeed;
uniform bool uTile;
uniform float uScaleFactor;
uniform float uBareAmt;
uniform vec3 uSunDir;
uniform float uTerrainShadow;
uniform float uHeightCoupling;
uniform bool uUseTerrain;

out vec2 vLocal;
out float vAngle;
out vec4 vColor;
out float vIsFlower;

${GLSL_NOISE_LIB}

vec2 getCloverWrapOffset(uint idx) {
  if (idx == 0u) return vec2( 0.0,  0.0);
  if (idx == 1u) return vec2( 1.0,  0.0);
  if (idx == 2u) return vec2(-1.0,  0.0);
  if (idx == 3u) return vec2( 0.0,  1.0);
  if (idx == 4u) return vec2( 0.0, -1.0);
  if (idx == 5u) return vec2( 1.0,  1.0);
  if (idx == 6u) return vec2(-1.0,  1.0);
  if (idx == 7u) return vec2( 1.0, -1.0);
  return vec2(-1.0, -1.0);
}

void main() {
  vLocal = vec2(0.0);
  vAngle = 0.0;
  vColor = vec4(0.0);
  vIsFlower = 0.0;

  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint cid = rawInst / wrapCount;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
  vec2 wrapOffset = getCloverWrapOffset(wrapIdx);

  uint baseH = pcgHash(cid * 2246822519u + (uSeed + 4127u) * 3266489917u);

  vec2 pos = vec2(hashToFloat(pcgHash(baseH + 1u)), hashToFloat(pcgHash(baseH + 2u)));
  float r = (2.2 + hashToFloat(pcgHash(baseH + 3u)) * 2.2) * uScaleFactor / 1024.0;
  float margin = r * 2.2;

  if (wrapOffset.x > 0.5 && pos.x > margin) { gl_Position = vec4(2.0); return; }
  if (wrapOffset.x < -0.5 && pos.x < 1.0 - margin) { gl_Position = vec4(2.0); return; }
  if (wrapOffset.y > 0.5 && pos.y > margin) { gl_Position = vec4(2.0); return; }
  if (wrapOffset.y < -0.5 && pos.y < 1.0 - margin) { gl_Position = vec4(2.0); return; }

  vec4 tData = texture(uTerrain, pos);
  if (uBareAmt > 0.001 && tData.a > 1.0 - uBareAmt * 0.86) {
    gl_Position = vec4(2.0);
    return;
  }

  float shadeMul = 1.0;
  if (uUseTerrain && uHeightCoupling > 0.005) {
    float h = tData.r;
    float nx = tData.g * 2.0 - 1.0;
    float ny = tData.b * 2.0 - 1.0;
    float nz = sqrt(max(0.01, 1.0 - nx * nx - ny * ny));
    float ndotl = nx * uSunDir.x + ny * uSunDir.y + nz * uSunDir.z;
    float slopeLight = 1.0 + (ndotl - uSunDir.z) * 1.25 * uTerrainShadow * uHeightCoupling;
    float creviceShade = 1.0 + (h - 0.5) * 0.45 * uTerrainShadow * uHeightCoupling;
    shadeMul = clamp(slopeLight * creviceShade, 0.35, 1.42);
  }

  vAngle = hashToFloat(pcgHash(baseH + 4u)) * 6.2831853;
  bool isFlower = hashToFloat(pcgHash(baseH + 5u)) < 0.14;
  vIsFlower = isFlower ? 1.0 : 0.0;

  if (isFlower) {
    vec3 fc = vec3(234.0, 238.0, 210.0) * shadeMul / 255.0;
    vColor = vec4(clamp(fc, 0.0, 1.0), 0.90);
  } else {
    float tint = (hashToFloat(pcgHash(baseH + 6u)) - 0.5) * 16.0;
    vec3 lc = vec3(68.0 + tint, 122.0 + tint * 0.6, 44.0) * shadeMul / 255.0;
    vColor = vec4(clamp(lc, 0.0, 1.0), 0.96);
  }

  // 2 triangles = 6 vertices for quad [-1.45, +1.45]
  vec2 corner;
  int vid = gl_VertexID;
  if      (vid == 0) corner = vec2(-1.45, -1.45);
  else if (vid == 1) corner = vec2( 1.45, -1.45);
  else if (vid == 2) corner = vec2( 1.45,  1.45);
  else if (vid == 3) corner = vec2(-1.45, -1.45);
  else if (vid == 4) corner = vec2( 1.45,  1.45);
  else               corner = vec2(-1.45,  1.45);

  vLocal = corner;
  vec2 p = pos + wrapOffset + corner * r;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

const CLOVER_FS = /* glsl */ `#version 300 es
precision highp float;
in vec2 vLocal;
in float vAngle;
in vec4 vColor;
in float vIsFlower;
out vec4 outColor;

void main() {
  float dMin = 999.0;
  float leafletR = vIsFlower > 0.5 ? 0.48 : 0.56;
  float offsetR = vIsFlower > 0.5 ? 0.52 : 0.70;
  int petals = vIsFlower > 0.5 ? 5 : 3;
  float stepAng = 6.2831853 / float(petals);

  for (int k = 0; k < 5; k++) {
    if (k >= petals) break;
    float a = vAngle + float(k) * stepAng;
    vec2 center = vec2(cos(a), sin(a)) * offsetR;
    dMin = min(dMin, length(vLocal - center) - leafletR);
  }

  // Tiny center core for wildflowers
  if (vIsFlower > 0.5) {
    dMin = min(dMin, length(vLocal) - 0.34);
  }

  float fw = max(0.02, fwidth(dMin));
  float mask = 1.0 - smoothstep(-fw, fw, dMin);
  if (mask < 0.01) discard;

  vec3 col = vColor.rgb;
  if (vIsFlower > 0.5) {
    // Warm golden wildflower center dot
    float core = 1.0 - smoothstep(0.18, 0.34, length(vLocal));
    col = mix(col, vec3(0.92, 0.78, 0.24), core);
  } else {
    // Subtle clover leaflet vein highlight
    float edgeShade = clamp(1.0 + dMin * 0.45, 0.75, 1.08);
    col *= edgeShade;
  }

  float a = vColor.a * mask;
  outColor = vec4(col * a, a);
}
`;

// =========================================================================
// PASS 5: <0.5ms GPU COMPOSITOR + COLOR GRADING + CLOUD SHADE + 2×2 VIEW
// =========================================================================
const COMPOSITE_FS = /* glsl */ `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uGround;
uniform sampler2D uGrass;
uniform sampler2D uClover;

uniform float uHueShift;
uniform float uSaturation;
uniform float uBrightness;
uniform float uTipClamp;
uniform float uMacroShade;
uniform bool uTile;
uniform uint uSeed;

uniform int uTileGrid;
uniform bool uShowSeams;
uniform float uCanvasSize;

${GLSL_NOISE_LIB}

vec3 rotateHueRGB(vec3 c, float deg) {
  if (abs(deg) < 0.01) return c;
  float rad = deg * 0.01745329252;
  float cosA = cos(rad);
  float sinA = sin(rad);
  float k = 0.33333333;
  float sq = 0.57735027;
  mat3 m = mat3(
    cosA + (1.0 - cosA) * k,         k * (1.0 - cosA) + sq * sinA,  k * (1.0 - cosA) - sq * sinA,
    k * (1.0 - cosA) - sq * sinA,    cosA + k * (1.0 - cosA),       k * (1.0 - cosA) + sq * sinA,
    k * (1.0 - cosA) + sq * sinA,    k * (1.0 - cosA) - sq * sinA,  cosA + k * (1.0 - cosA)
  );
  return m * c;
}

vec3 gradeFoliage(vec3 rgb) {
  vec3 c = rotateHueRGB(rgb, uHueShift);

  if (abs(uSaturation - 1.0) > 0.001) {
    float lum = dot(c, vec3(0.299, 0.587, 0.114));
    c = mix(vec3(lum), c, uSaturation);
  }

  c *= uBrightness;

  float maxLum = (152.0 + uTipClamp * 86.0) / 255.0;
  float curMax = max(c.r, max(c.g, c.b));
  if (curMax > maxLum) {
    c *= maxLum / curMax;
  }

  return clamp(c, vec3(4.0 / 255.0, 6.0 / 255.0, 2.0 / 255.0), vec3(245.0 / 255.0, 248.0 / 255.0, 235.0 / 255.0));
}

void main() {
  float g = float(max(1, uTileGrid));
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : vUv;

  vec3 col = texture(uGround, uv).rgb;

  vec4 grass = texture(uGrass, uv);
  if (grass.a > 0.0005) {
    vec3 gRgb = grass.rgb / grass.a;
    // Only apply full hue/sat/bri grading to non-black grass pixels; shadows stay neutral dark
    float luma = dot(gRgb, vec3(0.299, 0.587, 0.114));
    vec3 graded = gradeFoliage(gRgb);
    vec3 finalGrass = mix(gRgb, graded, smoothstep(0.025, 0.08, luma));
    col = mix(col, finalGrass, clamp(grass.a, 0.0, 1.0));
  }

  vec4 clover = texture(uClover, uv);
  if (clover.a > 0.0005) {
    vec3 cRgb = clover.rgb / clover.a;
    vec3 gradedC = gradeFoliage(cRgb);
    col = mix(col, gradedC, clamp(clover.a, 0.0, 1.0));
  }

  if (uMacroShade > 0.001) {
    float cloud = fbm2(uv + vec2(0.37, 0.19), 3.0, 2, uTile, uSeed + 503u);
    col *= 1.0 - uMacroShade * 0.50 * (1.0 - cloud);
  }

  if (uTileGrid > 1 && uShowSeams) {
    vec2 px = vUv * uCanvasSize;
    float cellPx = uCanvasSize / g;
    float lineW = max(1.1, uCanvasSize / 720.0);
    float dashPeriod = max(10.0, uCanvasSize / 90.0);
    float modX = mod(px.x + lineW, cellPx) - lineW;
    float modY = mod(px.y + lineW, cellPx) - lineW;
    bool innerX = px.x > cellPx * 0.5 && px.x < uCanvasSize - cellPx * 0.5;
    bool innerY = px.y > cellPx * 0.5 && px.y < uCanvasSize - cellPx * 0.5;
    bool onV = innerX && abs(modX) < lineW && mod(px.y, dashPeriod) < dashPeriod * 0.5;
    bool onH = innerY && abs(modY) < lineW && mod(px.x, dashPeriod) < dashPeriod * 0.5;
    if (onV || onH) {
      col = mix(col, vec3(0.51, 0.83, 0.45), 0.62);
    }
  }

  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// =========================================================================
// WEBGL2 UTILITIES
// =========================================================================
interface RenderTarget {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture;
  size: number;
}

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('Failed to create WebGL shader');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) || 'Unknown shader compile error';
    gl.deleteShader(shader);
    throw new Error(`Shader compile error: ${info}`);
  }
  return shader;
}

function createProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  if (!prog) throw new Error('Failed to create WebGL program');
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || 'Unknown program link error';
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${info}`);
  }
  return prog;
}

function createRenderTarget(
  gl: WebGL2RenderingContext,
  size: number,
  wrapMode: number
): RenderTarget {
  const tex = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!tex || !fbo) throw new Error('Failed to allocate GPU framebuffer');

  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);

  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);

  return { fbo, tex, size };
}

function deleteRenderTarget(gl: WebGL2RenderingContext, rt: RenderTarget | null): void {
  if (!rt) return;
  gl.deleteFramebuffer(rt.fbo);
  gl.deleteTexture(rt.tex);
}

// =========================================================================
// MAIN WEBGL2 MULTI-LAYER GRASS ENGINE
// =========================================================================
const BLADE_CHUNK_SIZE = 120000;
const TILED_BLADE_CHUNK_SIZE = 24000;

export class WebGLGrassEngine {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private maxTextureSize: number;
  private emptyVao: WebGLVertexArrayObject | null;

  private terrainProg: WebGLProgram;
  private groundProg: WebGLProgram;
  private grassProg: WebGLProgram;
  private cloverProg: WebGLProgram;
  private compositeProg: WebGLProgram;

  private terrainRT: RenderTarget | null = null;
  private groundRT: RenderTarget | null = null;
  private grassRT: RenderTarget | null = null;
  private cloverRT: RenderTarget | null = null;

  private uniformCache = new Map<WebGLProgram, Map<string, WebGLUniformLocation | null>>();

  // Cached state to know exactly which GPU layers are already valid
  private currentWorkRes = 0;
  private currentSeed = 0;
  private currentTile = false;
  private hasTerrain = false;
  private hasGround = false;
  private hasGrass = false;
  private hasClover = false;

  private activeCancel: (() => void) | null = null;
  private disposed = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL2 is not supported on this device or browser.');
    }
    this.gl = gl;
    this.maxTextureSize = Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE) as number);
    this.emptyVao = gl.createVertexArray();

    this.terrainProg = createProgram(gl, FULLSCREEN_VS, TERRAIN_FS);
    this.groundProg = createProgram(gl, FULLSCREEN_VS, GROUND_FS);
    this.grassProg = createProgram(gl, GRASS_VS, GRASS_FS);
    this.cloverProg = createProgram(gl, CLOVER_VS, CLOVER_FS);
    this.compositeProg = createProgram(gl, FULLSCREEN_VS, COMPOSITE_FS);

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DITHER);
  }

  public getMaxResolution(): number {
    return this.maxTextureSize;
  }

  public getCurrentWorkResolution(): number {
    return this.currentWorkRes;
  }

  private getLoc(prog: WebGLProgram, name: string): WebGLUniformLocation | null {
    let map = this.uniformCache.get(prog);
    if (!map) {
      map = new Map();
      this.uniformCache.set(prog, map);
    }
    if (!map.has(name)) {
      map.set(name, this.gl.getUniformLocation(prog, name));
    }
    return map.get(name) ?? null;
  }

  private ensureTargets(workRes: number, tile: boolean): boolean {
    const gl = this.gl;
    const clampedRes = Math.max(256, Math.min(workRes, this.maxTextureSize));
    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    let reallocated = false;

    if (!this.terrainRT) {
      this.terrainRT = createRenderTarget(gl, 512, wrapMode);
      this.hasTerrain = false;
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
    }

    if (this.currentWorkRes !== clampedRes || !this.groundRT || !this.grassRT || !this.cloverRT) {
      deleteRenderTarget(gl, this.groundRT);
      deleteRenderTarget(gl, this.grassRT);
      deleteRenderTarget(gl, this.cloverRT);

      this.groundRT = createRenderTarget(gl, clampedRes, wrapMode);
      this.grassRT = createRenderTarget(gl, clampedRes, wrapMode);
      this.cloverRT = createRenderTarget(gl, clampedRes, wrapMode);

      this.currentWorkRes = clampedRes;
      this.hasGround = false;
      this.hasGrass = false;
      this.hasClover = false;
      reallocated = true;
    } else {
      for (const rt of [this.groundRT, this.grassRT, this.cloverRT]) {
        gl.bindTexture(gl.TEXTURE_2D, rt.tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
      }
    }

    gl.bindTexture(gl.TEXTURE_2D, null);
    return reallocated;
  }

  private computeSunVectors(p: GrassParams) {
    // Flip Y for WebGL Y-up so sunAngle 315° shines from top-right (matching standard screen compass)
    const sunAz = (p.sunAngle * Math.PI) / 180;
    const sunEl = (p.sunElevation * Math.PI) / 180;
    const sunLx = Math.cos(sunAz) * Math.cos(sunEl);
    const sunLy = -Math.sin(sunAz) * Math.cos(sunEl);
    const sunLz = Math.sin(sunEl);

    const shadowRad = ((p.sunAngle + 180) * Math.PI) / 180;
    const sunShX = Math.cos(shadowRad);
    const sunShY = -Math.sin(shadowRad);
    const elevTan = Math.tan(sunEl);
    const shadowScale = (1 / Math.max(0.25, elevTan)) * p.shadowLength * 0.52;

    return { sunLx, sunLy, sunLz, sunShX, sunShY, shadowScale };
  }

  private getCombinedRelief(p: GrassParams): number {
    const lg = p.largeTerrainRelief / 100;
    const sm = p.terrainRelief / 100;
    return Math.min(1, Math.max(lg, sm) + Math.min(lg, sm) * 0.35);
  }

  // -----------------------------------------------------------------------
  // PASS 1: Terrain Heightmap (512×512, <0.5ms)
  // -----------------------------------------------------------------------
  private renderTerrainPass(p: GrassParams, seed: number, tile: boolean): void {
    const gl = this.gl;
    if (!this.terrainRT) return;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.terrainRT.fbo);
    gl.viewport(0, 0, this.terrainRT.size, this.terrainRT.size);
    gl.disable(gl.BLEND);

    gl.useProgram(this.terrainProg);
    gl.uniform1ui(this.getLoc(this.terrainProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.terrainProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uLargeRelief'), p.largeTerrainRelief / 100);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uLargeScale'), p.largeTerrainScale);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uSmallRelief'), p.terrainRelief / 100);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uSmallScale'), p.terrainScale);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uMicro'), p.terrainMicroBump / 100);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.hasTerrain = true;
  }

  // -----------------------------------------------------------------------
  // PASS 2: Ground / Soil / Pebbles / Hill-Shading (~1-2ms at 4K)
  // -----------------------------------------------------------------------
  private renderGroundPass(p: GrassParams, seed: number, tile: boolean): void {
    const gl = this.gl;
    if (!this.groundRT || !this.terrainRT) return;

    const { sunLx, sunLy, sunLz } = this.computeSunVectors(p);
    const combinedRelief = this.getCombinedRelief(p);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.groundRT.fbo);
    gl.viewport(0, 0, this.groundRT.size, this.groundRT.size);
    gl.disable(gl.BLEND);

    gl.useProgram(this.groundProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
    gl.uniform1i(this.getLoc(this.groundProg, 'uTerrain'), 0);

    gl.uniform1ui(this.getLoc(this.groundProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.groundProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilBri'), p.soilBrightness / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilWarmth'), p.soilWarmth / 50);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilGrit'), p.soilGrit / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilMoisture'), p.soilMoisture / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uBareAmt'), p.bareSoil / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uReliefAmt'), combinedRelief);
    gl.uniform1f(this.getLoc(this.groundProg, 'uTerrainShadow'), p.terrainShadow / 100);
    gl.uniform3f(this.getLoc(this.groundProg, 'uSunDir'), sunLx, sunLy, sunLz);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.hasGround = true;
  }

  // -----------------------------------------------------------------------
  // PASS 4: Clover & Wildflower Flecks (<1ms at 4K)
  // -----------------------------------------------------------------------
  private renderCloverPass(p: GrassParams, seed: number, tile: boolean): void {
    const gl = this.gl;
    if (!this.cloverRT || !this.terrainRT) return;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.cloverRT.fbo);
    gl.viewport(0, 0, this.cloverRT.size, this.cloverRT.size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (p.cloverFlecks <= 0) {
      this.hasClover = true;
      return;
    }

    const baseBladeTarget = Math.round(220000 * (p.density / 100));
    const cloverCount = Math.max(
      8,
      Math.round(baseBladeTarget * 0.24 * (p.cloverFlecks / 100) * 0.014)
    );

    const { sunLx, sunLy, sunLz } = this.computeSunVectors(p);
    const reliefAmt = this.getCombinedRelief(p);
    const heightCoupling =
      (p.heightGrassInfluence / 100) * Math.max(reliefAmt, p.terrainMicroBump / 200);
    const useTerrain = reliefAmt > 0.005 || p.terrainMicroBump > 0.5;

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(this.cloverProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
    gl.uniform1i(this.getLoc(this.cloverProg, 'uTerrain'), 0);

    gl.uniform1ui(this.getLoc(this.cloverProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.cloverProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uScaleFactor'), p.grassScale);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uBareAmt'), p.bareSoil / 100);
    gl.uniform3f(this.getLoc(this.cloverProg, 'uSunDir'), sunLx, sunLy, sunLz);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uTerrainShadow'), p.terrainShadow / 100);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uHeightCoupling'), heightCoupling);
    gl.uniform1i(this.getLoc(this.cloverProg, 'uUseTerrain'), useTerrain ? 1 : 0);

    gl.bindVertexArray(this.emptyVao);
    const wrapMultiplier = tile ? 9 : 1;
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, cloverCount * wrapMultiplier);

    this.hasClover = true;
  }

  // -----------------------------------------------------------------------
  // PASS 5: <0.5ms Compositor + Live Grading + Cloud Shade + 1×1..4×4 Grid
  // -----------------------------------------------------------------------
  public compositeToCanvas(
    p: GrassParams,
    seed: number,
    tile: boolean,
    view: RenderViewOptions,
    outputSize?: number
  ): void {
    if (this.disposed || !this.groundRT || !this.grassRT || !this.cloverRT) return;
    const gl = this.gl;

    const targetSize = Math.max(
      256,
      Math.min(outputSize ?? this.currentWorkRes, this.maxTextureSize)
    );
    if (this.canvas.width !== targetSize || this.canvas.height !== targetSize) {
      this.canvas.width = targetSize;
      this.canvas.height = targetSize;
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, targetSize, targetSize);
    gl.disable(gl.BLEND);

    gl.useProgram(this.compositeProg);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.groundRT.tex);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uGround'), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.grassRT.tex);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uGrass'), 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.cloverRT.tex);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uClover'), 2);

    gl.uniform1f(this.getLoc(this.compositeProg, 'uHueShift'), p.hueShift);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uSaturation'), p.saturation / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uBrightness'), p.brightness / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uTipClamp'), p.tipClamp / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uMacroShade'), p.macroShade / 100);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1ui(this.getLoc(this.compositeProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uTileGrid'), view.tileGrid);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uShowSeams'), view.showSeams ? 1 : 0);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uCanvasSize'), targetSize);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // -----------------------------------------------------------------------
  // INCREMENTAL MULTI-LAYER ORCHESTRATOR
  // Only re-runs the exact GPU layer(s) affected by `scope`!
  // -----------------------------------------------------------------------
  public renderDirty(options: IncrementalRenderOptions): RenderHandle {
    if (this.disposed) return { cancel: () => {} };

    // Cancel any in-flight chunked grass render cleanly
    this.activeCancel?.();
    this.activeCancel = null;

    const {
      scope,
      params: p,
      resolution,
      workResolution,
      seed,
      tile,
      view,
      onProgress,
      onComplete,
    } = options;

    const tStart = performance.now();
    const desiredWorkRes = Math.min(workResolution ?? resolution, this.maxTextureSize);
    const reallocated = this.ensureTargets(desiredWorkRes, tile);
    const globalChanged =
      reallocated || seed !== this.currentSeed || tile !== this.currentTile;

    this.currentSeed = seed;
    this.currentTile = tile;

    // Determine exact minimal passes needed
    const needTerrain =
      !this.hasTerrain || globalChanged || scope === 'all' || scope === 'terrain';
    const needGround =
      !this.hasGround ||
      needTerrain ||
      scope === 'ground' ||
      scope === 'all-lit';
    const needGrass =
      !this.hasGrass ||
      needTerrain ||
      scope === 'grass' ||
      scope === 'all-lit';
    const needClover =
      !this.hasClover ||
      needTerrain ||
      scope === 'clover' ||
      scope === 'all-lit' ||
      scope === 'grass'; // density/grassScale also influence clover count & size

    if (needTerrain) {
      this.renderTerrainPass(p, seed, tile);
    }
    if (needGround) {
      this.renderGroundPass(p, seed, tile);
    }
    if (needClover && !needGrass) {
      this.renderCloverPass(p, seed, tile);
    }

    // Fast path: Composite-only, Clover-only, or Ground-only (<0.5ms to ~2ms even at 4K!)
    if (!needGrass) {
      this.compositeToCanvas(p, seed, tile, view, this.currentWorkRes);
      onComplete?.(performance.now() - tStart, 0);
      return { cancel: () => {} };
    }

    // PASS 3: GPU Instanced Grass (chunked if huge blade count so mobile GPUs never stall)
    const gl = this.gl;
    if (!this.grassRT || !this.terrainRT) return { cancel: () => {} };

    const numSlices = Math.round(p.depthSlices);
    const baseBladeTarget = Math.round(220000 * (p.density / 100));

    interface SliceSpec {
      z: number;
      count: number;
      tBase: number;
      tMid: number;
      tTip: number;
      lenMul: number;
      wMul: number;
      shadow: number;
    }

    const slices: SliceSpec[] = [];
    let totalWeight = 0;
    for (let s = 0; s < numSlices; s++) {
      const z = (s + 0.5) / numSlices;
      totalWeight += 1.15 - z * 0.45;
    }

    const contrast = p.rootTipContrast / 100;
    const aoFactor = p.rootAO / 100;
    const shBaseAlpha = (p.shadowOpacity / 100) * 0.42;
    let totalBlades = 0;

    for (let s = 0; s < numSlices; s++) {
      const z = (s + 0.5) / numSlices;
      const w = 1.15 - z * 0.45;
      const count = Math.max(80, Math.round(baseBladeTarget * (w / totalWeight)));
      totalBlades += count;

      const layerBaseT = Math.max(0.02, z * (0.62 + (1 - aoFactor) * 0.25) - aoFactor * 0.14);
      const span = 0.16 + contrast * 0.44;
      const tBase = Math.max(0.02, layerBaseT);
      const tMid = Math.min(0.96, tBase + span * 0.52);
      const tTip = Math.min(1.0, tBase + span);

      slices.push({
        z,
        count,
        tBase,
        tMid,
        tTip,
        lenMul: 0.78 + z * 0.32,
        wMul: 1.18 - z * 0.44,
        shadow: s === 0 ? 0 : shBaseAlpha * (0.45 + Math.sin(z * Math.PI) * 0.55),
      });
    }

    // Clear transparent Grass FBO once before drawing slices
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
    gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    // Precompute resolution-independent UV-space constants
    const { sunLx, sunLy, sunLz, sunShX, sunShY, shadowScale } = this.computeSunVectors(p);
    const tuftCells = Math.max(8, Math.round(64 / p.grassScale));
    const tuftRadMax = (1 / tuftCells) * 0.58 * p.tuftSpread;
    const windRad = (-p.windDir * Math.PI) / 180; // Y-up flip
    const flowFreq = Math.max(1, Math.round(3 * p.flowScale));
    const reliefAmt = this.getCombinedRelief(p);
    const heightCoupling =
      (p.heightGrassInfluence / 100) * Math.max(reliefAmt, p.terrainMicroBump / 200);
    const useTerrain = reliefAmt > 0.005 || p.terrainMicroBump > 0.5;

    const lenBaseUV = (16.5 * p.bladeLength * p.grassScale) / 1024;
    const widthBaseUV = (1.05 * p.bladeWidth * p.grassScale) / 1024;
    const lenVar = p.lengthVar / 100;
    // Exact worst-case UV reach including length variation, slice/tuft/terrain height multipliers,
    // curvature, S-bend, and wind-flattened / low-sun cast shadows so blades never clip at tile edges
    const maxLenUV = lenBaseUV * (1 + 0.65 * lenVar) * 1.12 * 1.15 * 1.18;
    const maxCurveMul = 1.0 + (p.bladeCurvature / 100) * 0.85 + (p.bladeSBend / 100) * 0.55;
    const maxShadowMul = p.shadowOpacity > 0 ? shadowScale * 1.55 : 0;
    const wrapMargin = Math.min(1.0, maxLenUV * (maxCurveMul + maxShadowMul) + widthBaseUV * 4);

    const dryProb = p.dryStrawMix / 100;
    const emProb = dryProb + p.emeraldMix / 100;

    const bindGrassStaticUniforms = () => {
      if (!this.grassRT || !this.terrainRT) return;
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
      gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      gl.useProgram(this.grassProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
      gl.uniform1i(this.getLoc(this.grassProg, 'uTerrain'), 0);

      gl.uniform1ui(this.getLoc(this.grassProg, 'uSeed'), seed >>> 0);
      gl.uniform1i(this.getLoc(this.grassProg, 'uTile'), tile ? 1 : 0);
      gl.uniform1f(this.getLoc(this.grassProg, 'uWrapMargin'), wrapMargin);

      gl.uniform1f(this.getLoc(this.grassProg, 'uTuftCells'), tuftCells);
      gl.uniform1f(this.getLoc(this.grassProg, 'uTuftProb'), p.tuftClustering / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uTuftRadMax'), tuftRadMax);
      gl.uniform1f(this.getLoc(this.grassProg, 'uBareAmt'), p.bareSoil / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uSplay'), p.radialSplay / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uChaos'), p.dirChaos / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uWindStr'), p.windStrength / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uWindRad'), windRad);
      gl.uniform1f(this.getLoc(this.grassProg, 'uFlowStr'), p.organicFlow / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uFlowFreq'), flowFreq);
      gl.uniform1f(this.getLoc(this.grassProg, 'uUpright'), p.uprightness / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uLenBase'), lenBaseUV);
      gl.uniform1f(this.getLoc(this.grassProg, 'uLenVar'), lenVar);
      gl.uniform1f(this.getLoc(this.grassProg, 'uWidthBase'), widthBaseUV);
      gl.uniform1f(this.getLoc(this.grassProg, 'uTipTaper'), p.tipTaper / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uCurvBase'), (p.bladeCurvature / 100) * 0.85);
      gl.uniform1f(this.getLoc(this.grassProg, 'uSBendBase'), (p.bladeSBend / 100) * 0.55);

      gl.uniform1f(this.getLoc(this.grassProg, 'uColorVar'), p.colorVar / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uDryProb'), dryProb);
      gl.uniform1f(this.getLoc(this.grassProg, 'uEmProb'), emProb);
      gl.uniform1f(this.getLoc(this.grassProg, 'uTipSpecular'), p.tipSpecular / 100);
      gl.uniform3f(this.getLoc(this.grassProg, 'uSunDir'), sunLx, sunLy, sunLz);
      gl.uniform2f(this.getLoc(this.grassProg, 'uSunShadowDir'), sunShX, sunShY);
      gl.uniform1f(this.getLoc(this.grassProg, 'uShadowScale'), shadowScale);
      gl.uniform1f(this.getLoc(this.grassProg, 'uTerrainShadow'), p.terrainShadow / 100);
      gl.uniform1f(this.getLoc(this.grassProg, 'uHeightCoupling'), heightCoupling);
      gl.uniform1i(this.getLoc(this.grassProg, 'uUseTerrain'), useTerrain ? 1 : 0);

      gl.bindVertexArray(this.emptyVao);
    };

    const locOffset = this.getLoc(this.grassProg, 'uInstanceOffset');
    const locSliceIdx = this.getLoc(this.grassProg, 'uSliceIndex');
    const locSliceZ = this.getLoc(this.grassProg, 'uSliceZ');
    const locTBase = this.getLoc(this.grassProg, 'uTBase');
    const locTMid = this.getLoc(this.grassProg, 'uTMid');
    const locTTip = this.getLoc(this.grassProg, 'uTTip');
    const locLenMul = this.getLoc(this.grassProg, 'uLenMul');
    const locWMul = this.getLoc(this.grassProg, 'uWMul');
    const locShadowA = this.getLoc(this.grassProg, 'uShadowAlpha');
    const locUpper = this.getLoc(this.grassProg, 'uIsUpperLayer');

    const wrapMultiplier = tile ? 9 : 1;
    const chunkSize = tile ? TILED_BLADE_CHUNK_SIZE : BLADE_CHUNK_SIZE;

    // Small/medium renders (<= 300K blades at <= 2K): finish synchronously in ONE frame for true instant feel!
    const runSync = totalBlades <= 300000 && this.currentWorkRes <= 2048;

    if (runSync) {
      bindGrassStaticUniforms();
      for (let s = 0; s < slices.length; s++) {
        const L = slices[s];
        gl.uniform1ui(locSliceIdx, s >>> 0);
        gl.uniform1f(locSliceZ, L.z);
        gl.uniform1f(locTBase, L.tBase);
        gl.uniform1f(locTMid, L.tMid);
        gl.uniform1f(locTTip, L.tTip);
        gl.uniform1f(locLenMul, L.lenMul);
        gl.uniform1f(locWMul, L.wMul);
        gl.uniform1f(locShadowA, L.shadow);
        gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);

        for (let offset = 0; offset < L.count; offset += chunkSize) {
          const batch = Math.min(chunkSize, L.count - offset);
          gl.uniform1ui(locOffset, offset >>> 0);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 33, batch * wrapMultiplier);
        }
      }

      this.hasGrass = true;
      if (needClover) {
        this.renderCloverPass(p, seed, tile);
      }
      this.compositeToCanvas(p, seed, tile, view, this.currentWorkRes);
      onComplete?.(performance.now() - tStart, totalBlades);
      return { cancel: () => {} };
    }

    // Large renders (3K/4K or 300%-500% density): dispatch smoothly across RAF frames so UI & mobile GPUs stay responsive
    let cancelled = false;
    let rafId = 0;
    let sliceIdx = 0;
    let instanceOffset = 0;
    let renderedBlades = 0;
    // Budget fewer blades per frame at 4K so mobile GPUs never hit TDR watchdog
    const bladesPerFrame = this.currentWorkRes >= 3072 ? 120000 : 220000;

    const cancel = () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
      if (this.activeCancel === cancel) this.activeCancel = null;
    };
    this.activeCancel = cancel;

    const stepFrame = () => {
      if (cancelled || this.disposed) return;

      bindGrassStaticUniforms();
      let dispatchedThisFrame = 0;

      while (sliceIdx < slices.length && dispatchedThisFrame < bladesPerFrame) {
        const L = slices[sliceIdx];
        gl.uniform1ui(locSliceIdx, sliceIdx >>> 0);
        gl.uniform1f(locSliceZ, L.z);
        gl.uniform1f(locTBase, L.tBase);
        gl.uniform1f(locTMid, L.tMid);
        gl.uniform1f(locTTip, L.tTip);
        gl.uniform1f(locLenMul, L.lenMul);
        gl.uniform1f(locWMul, L.wMul);
        gl.uniform1f(locShadowA, L.shadow);
        gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);

        const remainingInSlice = L.count - instanceOffset;
        const allowed = Math.min(chunkSize, bladesPerFrame - dispatchedThisFrame);
        const batch = Math.min(remainingInSlice, Math.max(8000, allowed));

        gl.uniform1ui(locOffset, instanceOffset >>> 0);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 33, batch * wrapMultiplier);

        instanceOffset += batch;
        renderedBlades += batch;
        dispatchedThisFrame += batch;

        if (instanceOffset >= L.count) {
          sliceIdx++;
          instanceOffset = 0;
        }
      }

      if (sliceIdx < slices.length) {
        // Show crisp progressive build on canvas while remaining chunks finish
        this.compositeToCanvas(p, seed, tile, view, this.currentWorkRes);
        gl.flush();
        const pct = Math.min(99, Math.round((renderedBlades / totalBlades) * 100));
        onProgress?.({
          label: `${pct}%`,
          pct,
          renderedBlades,
          totalBlades,
        });
        rafId = requestAnimationFrame(stepFrame);
      } else {
        this.hasGrass = true;
        if (needClover) {
          this.renderCloverPass(p, seed, tile);
        }
        this.compositeToCanvas(p, seed, tile, view, this.currentWorkRes);
        gl.flush();
        if (this.activeCancel === cancel) this.activeCancel = null;
        onProgress?.({
          label: '100%',
          pct: 100,
          renderedBlades: totalBlades,
          totalBlades,
        });
        onComplete?.(performance.now() - tStart, totalBlades);
      }
    };

    stepFrame();
    return { cancel };
  }

  /**
   * Capture a clean single-tile (non-2x2) thumbnail synchronously, even while 2×2 preview is active.
   */
  public withSingleTileFrame<T>(
    p: GrassParams,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    fn: (canvas: HTMLCanvasElement) => T
  ): T {
    if (currentView.tileGrid > 1) {
      this.compositeToCanvas(p, seed, tile, { tileGrid: 1, showSeams: false }, this.currentWorkRes);
      this.gl.finish();
    }
    const result = fn(this.canvas);
    if (currentView.tileGrid > 1) {
      this.compositeToCanvas(p, seed, tile, currentView, this.currentWorkRes);
    }
    return result;
  }

  /**
   * Export a clean single-tile PNG Blob asynchronously, restoring multi-tile view only after blob capture completes.
   */
  public async exportPNGBlob(
    p: GrassParams,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions
  ): Promise<Blob | null> {
    if (this.disposed) return null;
    if (currentView.tileGrid > 1) {
      this.compositeToCanvas(p, seed, tile, { tileGrid: 1, showSeams: false }, this.currentWorkRes);
      this.gl.finish();
    }
    const blob = await new Promise<Blob | null>((resolve) => {
      if (this.canvas.toBlob) {
        this.canvas.toBlob((b) => resolve(b), 'image/png');
      } else {
        resolve(null);
      }
    });
    if (!this.disposed && currentView.tileGrid > 1) {
      this.compositeToCanvas(p, seed, tile, currentView, this.currentWorkRes);
    }
    return blob;
  }

  public dispose(): void {
    this.activeCancel?.();
    this.activeCancel = null;
    this.disposed = true;

    const gl = this.gl;
    deleteRenderTarget(gl, this.terrainRT);
    deleteRenderTarget(gl, this.groundRT);
    deleteRenderTarget(gl, this.grassRT);
    deleteRenderTarget(gl, this.cloverRT);
    this.terrainRT = null;
    this.groundRT = null;
    this.grassRT = null;
    this.cloverRT = null;

    gl.deleteProgram(this.terrainProg);
    gl.deleteProgram(this.groundProg);
    gl.deleteProgram(this.grassProg);
    gl.deleteProgram(this.cloverProg);
    gl.deleteProgram(this.compositeProg);
    if (this.emptyVao) gl.deleteVertexArray(this.emptyVao);
    this.uniformCache.clear();
  }
}
