import type {
  DetailLevel,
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
  detailLevel: DetailLevel;
  params: GrassParams;
  resolution: TextureResolution;
  /** Optional internal render resolution override (e.g. 1280 while scrubbing 4K/8K grass) */
  workResolution?: number;
  seed: number;
  tile: boolean;
  view: RenderViewOptions;
  onProgress?: (progress: RenderProgress) => void;
  onComplete?: (elapsedMs: number, totalBlades: number) => void;
}

function lodToInt(lod: DetailLevel): number {
  if (lod === 'low') return 0;
  if (lod === 'medium') return 1;
  if (lod === 'high') return 2;
  return 3;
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

// Shared grass blade palette & toroidal wrap helper for 100% cross-LOD continuity
const GLSL_GRASS_SHARED = /* glsl */ `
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

vec3 evalNeutralBladeColor(float t, float warmth, int variant, float shadeMul, bool isTipSpec, float colorVar, float tipSpecular) {
  vec3 c = sampleBasePalette(t);
  c.r += warmth * 15.0 * colorVar;
  c.g += warmth *  8.0 * colorVar;
  c.b -= warmth *  5.0 * colorVar;

  if (variant == 1) {
    c += vec3(-14.0, 6.0, 11.0);
  } else if (variant == 2) {
    vec3 dry = vec3(122.0 + t * 44.0, 116.0 + t * 36.0, 54.0 + t * 20.0);
    c = mix(c, dry, 0.75);
  }

  c *= shadeMul;

  if (isTipSpec && tipSpecular > 0.0) {
    float sp = tipSpecular * 38.0;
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
`;

// =========================================================================
// FULLSCREEN TRIANGLE VERTEX SHADER (Zero VBO)
// =========================================================================
const FULLSCREEN_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
out vec2 vUv;
void main() {
  vec2 pos = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

// =========================================================================
// PASS 1: TERRAIN HEIGHTMAP + BALANCED NORMALS + BARE SOIL MASK (512×512)
// Shared identically across all 4 LOD tiers for strict spatial continuity!
// =========================================================================
const TERRAIN_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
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

vec3 evalTerrainLayers(vec2 uv, float largeFreq, float smallFreq) {
  float largeH = 0.0;
  if (uLargeRelief > 0.001) {
    largeH = smoothPeriodicNoise(uv, largeFreq, 2, 0.25, uTile, uSeed + 503u);
  }

  float smallH = 0.0;
  if (uSmallRelief > 0.001) {
    smallH = smoothPeriodicNoise(uv + vec2(0.31, 0.67), smallFreq, 2, 0.38, uTile, uSeed + 911u);
  }

  float microH = 0.0;
  if (uMicro > 0.001) {
    microH = smoothPeriodicNoise(uv + vec2(0.13, 0.53), 22.0, 2, 0.42, uTile, uSeed + 1423u);
  }

  return vec3(largeH, smallH, microH);
}

void main() {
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

  vec3 dx = (lR - lL) * 256.0;
  vec3 dy = (lU - lD) * 256.0;

  float wLarge = (uLargeRelief * 0.28) / (0.65 + largeFreq * 0.35);
  float wSmall = (uSmallRelief * 0.24) / (0.55 + smallFreq * 0.38);
  float wMicro = (uMicro * 0.14) / (0.55 + 22.0 * 0.38);

  float dhdx = dx.x * wLarge + dx.y * wSmall + dx.z * wMicro;
  float dhdy = dy.x * wLarge + dy.y * wSmall + dy.z * wMicro;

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
// PASS 2: GROUND / SOIL / PEBBLES / THATCH / HILL-SHADING (All 4 LODs)
// =========================================================================
const GROUND_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uTerrain;
uniform vec4 uUvRect;
uniform int uLod;
uniform float uPixelGridRes;
uniform uint uSeed;
uniform bool uTile;
uniform float uSoilBri;
uniform float uSoilWarmth;
uniform float uSoilGrit;
uniform float uSoilMoisture;
uniform float uBareAmt;
uniform float uReliefAmt;
uniform float uTerrainShadow;
uniform float uMaxThatch;
uniform vec3 uSunDir;

${GLSL_NOISE_LIB}

void main() {
  vec2 uv = uUvRect.xy + vUv * uUvRect.zw;
  if (uLod == 0) {
    uv = (floor(uv * uPixelGridRes) + 0.5) / uPixelGridRes;
  }

  float gritGrid = uLod == 0 ? max(16.0, uPixelGridRes) : (uLod == 1 ? 160.0 : (uLod == 3 ? 2048.0 : 1024.0));
  vec2 gCoord = floor(uv * gritGrid);
  if (uTile) gCoord = mod(gCoord, gritGrid);
  float grain = randFrom(uint(gCoord.x), uint(gCoord.y), uSeed + 101u);

  float pebbleGrid = uLod == 0 ? max(8.0, floor(uPixelGridRes * 0.5)) : (uLod == 1 ? 72.0 : (uLod == 3 ? 640.0 : 384.0));
  vec2 pCoord = floor(uv * pebbleGrid);
  if (uTile) pCoord = mod(pCoord, pebbleGrid);
  float pebble = randFrom(uint(pCoord.x), uint(pCoord.y), uSeed + 233u);

  // Medium painterly smooths harsh sand speckles into lush oil wash patches
  if (uLod == 1) {
    float wash = fbm2(uv + vec2(0.11, 0.27), 10.0, 3, uTile, uSeed + 149u);
    grain = mix(grain, wash, 0.72);
    pebble = mix(pebble, fbm2(uv + vec2(0.41, 0.19), 18.0, 2, uTile, uSeed + 263u), 0.75);
  }

  float g2 = grain * grain;
  float gritPulse = 1.0;
  if (uSoilGrit > 0.01) {
    if (uLod == 1) {
      gritPulse = 0.86 + grain * 0.30;
    } else {
      if (grain > 0.962 || pebble > 0.985) gritPulse = 1.52;
      else if (grain < 0.06) gritPulse = 0.54;
    }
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

  vec4 tData = texture(uTerrain, uv);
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

  // Max LOD: Multi-scale pebble relief, damp moss/humus pockets, and micro fallen thatch fibers
  if (uLod == 3) {
    // Organic humus clumps & subtle damp moss micro-patches
    float humus = fbm2(uv + vec2(0.17, 0.83), 24.0, 3, uTile, uSeed + 1777u);
    col *= 0.84 + humus * 0.34;
    if (uSoilMoisture > 0.05) {
      float mossMask = smoothstep(0.56, 0.82, fbm2(uv + vec2(0.62, 0.21), 16.0, 3, uTile, uSeed + 1889u))
        * (1.0 - smoothstep(0.2, 0.8, h)) * uSoilMoisture;
      col = mix(col, vec3(24.0, 44.0, 14.0) * soilBri, mossMask * 0.55);
    }

    // Fine directional fallen straw / dead grass thatch in understory (100% tile-seamless integer lattice)
    if (uMaxThatch > 0.01) {
      vec2 tCellA = floor(uv * vec2(180.0, 540.0));
      vec2 tCellB = floor(vec2((uv.x + uv.y) * 180.0, (uv.x - uv.y) * 480.0));
      if (uTile) {
        tCellA = mod(tCellA, vec2(180.0, 540.0));
        tCellB = mod(tCellB, vec2(180.0, 480.0));
      } else {
        tCellB = abs(tCellB);
      }
      float fiberA = randFrom(uint(tCellA.x), uint(tCellA.y), uSeed + 2111u);
      float fiberB = randFrom(uint(tCellB.x), uint(tCellB.y), uSeed + 2237u);
      float strawMask = max(
        smoothstep(0.90, 0.99, fiberA),
        smoothstep(0.91, 0.99, fiberB)
      ) * uMaxThatch;
      vec3 thatchCol = vec3(92.0 + grain * 26.0, 76.0 + grain * 20.0, 38.0 + grain * 10.0) * soilBri;
      col = mix(col, thatchCol, strawMask * 0.72);
    }

    // Subtle directional sun catch on coarser pebbles (tile-seamless)
    if (uSoilGrit > 0.05) {
      vec2 stonePos = fract(uv * 320.0) - 0.5;
      float stoneDist = length(stonePos);
      vec2 sCell = floor(uv * 320.0);
      if (uTile) sCell = mod(sCell, 320.0);
      float stonePick = randFrom(uint(sCell.x), uint(sCell.y), uSeed + 2459u);
      if (stonePick > 0.88 && stoneDist < 0.36) {
        float rim = clamp(dot(normalize(stonePos + vec2(0.001)), uSunDir.xy), -1.0, 1.0);
        float stoneShade = 1.0 + rim * 0.42 * uSoilGrit;
        vec3 pebbleCol = vec3(74.0, 68.0, 56.0) * soilBri * stoneShade;
        col = mix(col, pebbleCol, (1.0 - smoothstep(0.22, 0.36, stoneDist)) * uSoilGrit * 0.65);
      }
    }
  }

  // Terrain hill-shading & crevice dampness
  float nz = sqrt(max(0.01, 1.0 - nx * nx - ny * ny));
  float ndotl = nx * uSunDir.x + ny * uSunDir.y + nz * uSunDir.z;
  float slopeShade = 1.0 + (ndotl - uSunDir.z) * (1.45 * uTerrainShadow + 0.35 * uReliefAmt);
  float creviceAO = 1.0 - (1.0 - h) * (0.48 * uTerrainShadow * uReliefAmt + 0.38 * uSoilMoisture);
  float terrainMul = clamp(slopeShade * creviceAO, 0.24, 1.65);

  col *= terrainMul;

  // Painterly ground temperature shift (cool mossy shadow crevices, warm sunlit earth)
  if (uLod == 1) {
    float coolShadow = clamp(1.0 - terrainMul, 0.0, 0.6);
    col.r -= coolShadow * 6.0;
    col.b += coolShadow * 10.0;
  }

  outColor = vec4(clamp(col / 255.0, vec3(2.0 / 255.0), vec3(1.0)), 1.0);
}
`;

// =========================================================================
// PASS 3A: HIGH LOD GRASS BLADES (Existing 3-Segment Engine — 33 Verts/Inst)
// Preserved faithfully so "High" matches the existing generator!
// =========================================================================
const GRASS_HIGH_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTerrain;
uniform vec4 uUvRect;
uniform uint uSeed;
uniform uint uInstanceOffset;
uniform uint uSliceIndex;
uniform bool uTile;
uniform float uWrapMargin;

uniform float uSliceZ;
uniform float uTBase;
uniform float uTMid;
uniform float uTTip;
uniform float uLenMul;
uniform float uWMul;
uniform float uShadowAlpha;
uniform bool uIsUpperLayer;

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
${GLSL_GRASS_SHARED}

void main() {
  vColor = vec4(0.0);
  vAcross = 0.0;
  vIsShadow = 0.0;

  int vid = gl_VertexID;
  bool isShadow = vid < 15;

  if (isShadow && uShadowAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vIsShadow = 1.0;
    return;
  }

  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint bladeId = (rawInst / wrapCount) + uInstanceOffset;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
  vec2 wrapOffset = getWrapOffset(wrapIdx);

  uint baseHash = pcgHash(bladeId * 1664525u + uSliceIndex * 1013904223u + uSeed * 747796405u);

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

  vec2 root = pos + wrapOffset;

  // Early edge-wrap and quadrant cull
  if (root.x + uWrapMargin < uUvRect.x || root.x - uWrapMargin > uUvRect.x + uUvRect.z ||
      root.y + uWrapMargin < uUvRect.y || root.y - uWrapMargin > uUvRect.y + uUvRect.w) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec4 tData = texture(uTerrain, pos);
  if (uBareAmt > 0.001 && tData.a > 1.0 - uBareAmt * 0.86) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  if (uFlowStr > 0.001) {
    float fAng = fbm2(pos, uFlowFreq, 2, uTile, uSeed + 503u) * PI2 * 2.0;
    float fDiff = atan(sin(fAng - azimuth), cos(fAng - azimuth));
    azimuth += fDiff * uFlowStr;
  }

  if (uWindStr > 0.001) {
    float diff = atan(sin(uWindRad - azimuth), cos(uWindRad - azimuth));
    azimuth += diff * uWindStr * (1.0 - uChaos * 0.35);
  }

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

    vec3 colBase = evalNeutralBladeColor(uTBase + jit * 0.5, warmth, variant, terrainShadeMul, false, uColorVar, uTipSpecular);
    vec3 colMid  = evalNeutralBladeColor(uTMid  + jit, warmth, variant, terrainShadeMul, false, uColorVar, uTipSpecular);
    vec3 colTip  = evalNeutralBladeColor(uTTip  + jit + (isSteep ? 0.03 : 0.0), warmth + 0.08, variant, terrainShadeMul, tipSpec, uColorVar, uTipSpecular);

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

  vec2 subPos = (finalPos - uUvRect.xy) / uUvRect.zw;
  gl_Position = vec4(subPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const GRASS_HIGH_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec4 vColor;
in float vAcross;
in float vIsShadow;
out vec4 outColor;

void main() {
  float a = vColor.a;
  float fw = min(0.45, fwidth(vAcross));
  if (vIsShadow > 0.5) {
    float edge = 1.0 - smoothstep(0.55, 1.05, abs(vAcross));
    a *= mix(0.65, 1.0, edge);
    outColor = vec4(vColor.rgb * a, a);
  } else {
    float aa = 1.0 - smoothstep(1.0 - fw * 0.75, 1.0 + fw * 0.25, abs(vAcross));
    float midrib = 1.0 + (1.0 - abs(vAcross)) * 0.045;
    float finalA = a * aa;
    if (finalA < 0.01) discard;
    outColor = vec4(clamp(vColor.rgb * midrib, 0.0, 1.0) * finalA, finalA);
  }
}
`;

// =========================================================================
// PASS 3B: MAX LOD ULTRA-BOTANICAL 6-SEGMENT GRASS (69 Verts/Instance)
// • 6 smooth cubic-arch segments + organic ribbon twist & V-fold cross-section
// • 6-segment tapered penumbra shadow
// • Continuous root-to-tip botanical color gradient + sheath darkening + dry micro-tips
// • Longitudinal leaf veins, raised central midrib, backlit SSS & cuticle/dew sheen
// =========================================================================
const GRASS_MAX_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTerrain;
uniform vec4 uUvRect;
uniform uint uSeed;
uniform uint uInstanceOffset;
uniform uint uSliceIndex;
uniform bool uTile;
uniform float uWrapMargin;

uniform float uSliceZ;
uniform float uTBase;
uniform float uTMid;
uniform float uTTip;
uniform float uLenMul;
uniform float uWMul;
uniform float uShadowAlpha;
uniform bool uIsUpperLayer;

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

out vec3 vColBase;
out vec3 vColMid;
out vec3 vColTip;
out vec4 vShadowCol;
out float vAlong;
out float vAcross;
out float vIsShadow;
out float vSunDot;
out float vCrossLight;
out float vBladeRand;
out float vTipSpecFlag;

${GLSL_NOISE_LIB}
${GLSL_GRASS_SHARED}

vec2 evalMaxSpine(
  float t,
  vec2 root,
  vec2 dir,
  vec2 perp,
  float projLen,
  float bend,
  float wave,
  float droop
) {
  // Natural botanical arch: steeper near root, smooth gravity curve outward toward tip
  float forward = projLen * (t * (0.90 + 0.10 * t) + droop * t * t * t * 0.14);
  float lateral = bend * (t * t * (0.92 + 0.18 * t)) + wave * sin(t * 5.2) * (0.28 + 0.72 * t);
  return root + dir * forward + perp * lateral;
}

float evalMaxWidth(float t, float halfW, float tipTaper, float twistPhase, float twistRate) {
  // Real grass leaf profile: slight root sheath narrowing, fuller lower-mid blade, fine needle taper
  float sheath = mix(0.86, 1.05, smoothstep(0.0, 0.22, t));
  float taperT = clamp((t - 0.18) / 0.82, 0.0, 1.0);
  float taper = mix(1.0, (1.0 - tipTaper) * 0.34, taperT > 0.0 ? pow(taperT, 1.32) : 0.0);
  // Subtle 3D ribbon perspective twist along length
  float twist = 0.72 + 0.28 * abs(cos(twistPhase + t * twistRate));
  return halfW * sheath * taper * twist;
}

void main() {
  vColBase = vec3(0.0);
  vColMid = vec3(0.0);
  vColTip = vec3(0.0);
  vShadowCol = vec4(0.0);
  vAlong = 0.0;
  vAcross = 0.0;
  vIsShadow = 0.0;
  vSunDot = 0.5;
  vCrossLight = 0.0;
  vBladeRand = 0.0;
  vTipSpecFlag = 0.0;

  // 33 shadow verts (5 quads + 1 tip tri) + 36 blade verts (6 quads) = 69 verts/instance
  int vid = gl_VertexID;
  bool isShadow = vid < 33;

  if (isShadow && uShadowAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vIsShadow = 1.0;
    return;
  }

  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint bladeId = (rawInst / wrapCount) + uInstanceOffset;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
  vec2 wrapOffset = getWrapOffset(wrapIdx);

  uint baseHash = pcgHash(bladeId * 1664525u + uSliceIndex * 1013904223u + uSeed * 747796405u);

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

  vec2 root = pos + wrapOffset;

  if (root.x + uWrapMargin < uUvRect.x || root.x - uWrapMargin > uUvRect.x + uUvRect.z ||
      root.y + uWrapMargin < uUvRect.y || root.y - uWrapMargin > uUvRect.y + uUvRect.w) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec4 tData = texture(uTerrain, pos);
  if (uBareAmt > 0.001 && tData.a > 1.0 - uBareAmt * 0.86) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  if (uFlowStr > 0.001) {
    float fAng = fbm2(pos, uFlowFreq, 2, uTile, uSeed + 503u) * PI2 * 2.0;
    float fDiff = atan(sin(fAng - azimuth), cos(fAng - azimuth));
    azimuth += fDiff * uFlowStr;
  }

  if (uWindStr > 0.001) {
    float diff = atan(sin(uWindRad - azimuth), cos(uWindRad - azimuth));
    azimuth += diff * uWindStr * (1.0 - uChaos * 0.35);
  }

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

  uint h8  = pcgHash(baseHash + 8u);
  uint h9  = pcgHash(baseHash + 9u);
  uint h10 = pcgHash(baseHash + 10u);
  uint h11 = pcgHash(baseHash + 11u);
  uint h12 = pcgHash(baseHash + 12u);
  uint h13 = pcgHash(baseHash + 13u);
  uint h14 = pcgHash(baseHash + 14u);
  uint h15 = pcgHash(baseHash + 15u);
  uint h16 = pcgHash(baseHash + 16u);
  uint h17 = pcgHash(baseHash + 17u);

  bool isSteep = hashToFloat(h7) < (0.18 + uUpright * 0.45);
  float inclDeg = isSteep
    ? (7.0 + hashToFloat(h8) * (18.0 + (1.0 - uUpright) * 20.0))
    : (22.0 + hashToFloat(h8) * (56.0 - uUpright * 26.0));
  inclDeg = min(82.0, inclDeg + uWindStr * 24.0 + terrainTiltBoost);
  float inclRad = inclDeg * 0.01745329252;

  float len3D = uLenBase * (1.0 + (hashToFloat(h9) - 0.5) * 1.35 * uLenVar) * uLenMul * localScale * terrainHeightScale;
  float projLen = max(0.0011, len3D * sin(inclRad));
  float tipHeightZ = len3D * cos(inclRad);
  float halfW = uWidthBase * (0.64 + hashToFloat(h10) * 0.68) * uWMul;

  float curveAmt = (hashToFloat(h11) - 0.5) * 2.0 * uCurvBase * (isSteep ? 0.52 : 1.08);
  float sBendAmt = (hashToFloat(h12) - 0.5) * 2.0 * uSBendBase * 1.15;
  float droop = 0.25 + hashToFloat(h16) * 0.75;
  float twistPhase = hashToFloat(h17) * PI2;
  float twistRate = 0.8 + hashToFloat(pcgHash(baseHash + 18u)) * 1.6;

  vec2 dir = vec2(cos(azimuth), sin(azimuth));
  vec2 perp = vec2(-dir.y, dir.x);
  float bend = projLen * curveAmt;
  float wave = projLen * sBendAmt;

  vec2 finalPos;
  const float INV6 = 1.0 / 6.0;

  if (isShadow) {
    // 6-segment cast shadow: segs 0..4 are quads (30 verts), seg 5 is tip triangle (3 verts)
    float shLen = tipHeightZ * uShadowScale * terrainShMul;
    float tCoord;
    float side;
    if (vid < 30) {
      int seg = vid / 6;
      int lv = vid - seg * 6;
      float t0 = float(seg) * INV6;
      float t1 = float(seg + 1) * INV6;
      if      (lv == 0) { tCoord = t0; side =  1.0; }
      else if (lv == 1) { tCoord = t1; side =  1.0; }
      else if (lv == 2) { tCoord = t1; side = -1.0; }
      else if (lv == 3) { tCoord = t0; side =  1.0; }
      else if (lv == 4) { tCoord = t1; side = -1.0; }
      else              { tCoord = t0; side = -1.0; }
    } else {
      int lv = vid - 30;
      if      (lv == 0) { tCoord = 5.0 * INV6; side =  1.0; }
      else if (lv == 1) { tCoord = 1.0;        side =  0.0; }
      else              { tCoord = 5.0 * INV6; side = -1.0; }
    }

    vec2 spine = evalMaxSpine(tCoord, root, dir, perp, projLen, bend, wave, droop);
    float archZ = sin(tCoord * 1.50);
    vec2 shPos = spine + uSunShadowDir * (shLen * (0.06 + 0.94 * archZ));
    // Slight penumbra widening toward tip
    float sw = halfW * (1.14 - tCoord * 0.68) * (1.0 + tCoord * 0.18);

    // Local perpendicular along curve tangent
    vec2 spineNext = evalMaxSpine(min(1.0, tCoord + 0.05), root, dir, perp, projLen, bend, wave, droop);
    vec2 tang = normalize(spineNext - spine + dir * 1e-5);
    vec2 segPerp = vec2(-tang.y, tang.x);

    finalPos = shPos + segPerp * (sw * side);
    vAcross = side;
    vAlong = tCoord;
    vShadowCol = vec4(4.0 / 255.0, 10.0 / 255.0, 3.0 / 255.0, uShadowAlpha);
    vIsShadow = 1.0;
  } else {
    int bvid = vid - 33;
    int seg = bvid / 6;
    int lv = bvid - seg * 6;
    float t0 = float(seg) * INV6;
    float t1 = float(seg + 1) * INV6;

    float tCoord;
    float side;
    if      (lv == 0) { tCoord = t0; side =  1.0; }
    else if (lv == 1) { tCoord = t1; side =  1.0; }
    else if (lv == 2) { tCoord = t1; side = -1.0; }
    else if (lv == 3) { tCoord = t0; side =  1.0; }
    else if (lv == 4) { tCoord = t1; side = -1.0; }
    else              { tCoord = t0; side = -1.0; }

    vec2 spine = evalMaxSpine(tCoord, root, dir, perp, projLen, bend, wave, droop);
    vec2 spinePrev = evalMaxSpine(max(0.0, tCoord - 0.04), root, dir, perp, projLen, bend, wave, droop);
    vec2 spineNext = evalMaxSpine(min(1.0, tCoord + 0.04), root, dir, perp, projLen, bend, wave, droop);
    vec2 tang = normalize(spineNext - spinePrev + dir * 1e-5);
    vec2 segPerp = vec2(-tang.y, tang.x);

    float w = evalMaxWidth(tCoord, halfW, uTipTaper, twistPhase, twistRate);
    finalPos = spine + segPerp * (w * side);

    // 3D leaf normal approximation along arch for realistic directional + SSS lighting
    float slopeZ = cos(tCoord * 1.48) * cos(inclRad);
    vec3 bladeNorm = normalize(vec3(-tang * slopeZ * 0.72, max(0.25, sin(inclRad) + 0.35 * tCoord)));
    vSunDot = clamp(dot(bladeNorm, uSunDir), 0.0, 1.0);
    vCrossLight = clamp(dot(segPerp, uSunDir.xy), -1.0, 1.0);

    float vr = hashToFloat(h13);
    int variant = vr < uDryProb ? 2 : (vr < uEmProb ? 1 : 0);
    float warmth = localTint + (hashToFloat(h14) - 0.5) * 0.85;
    float jit = (hashToFloat(h15) - 0.5) * 0.085;
    bool tipSpec = uIsUpperLayer && (hashToFloat(h16) < 0.42);

    // Subtle directional sun modulation per blade orientation
    float dirLight = clamp(0.84 + vSunDot * 0.32, 0.72, 1.18);
    float combinedShade = terrainShadeMul * dirLight;

    vColBase = evalNeutralBladeColor(uTBase + jit * 0.5, warmth, variant, combinedShade, false, uColorVar, uTipSpecular);
    vColMid  = evalNeutralBladeColor(uTMid  + jit, warmth, variant, combinedShade, false, uColorVar, uTipSpecular);
    vColTip  = evalNeutralBladeColor(uTTip  + jit + (isSteep ? 0.03 : 0.0), warmth + 0.08, variant, combinedShade, false, uColorVar, uTipSpecular);

    vAlong = tCoord;
    vAcross = (tCoord > 0.99 && uTipTaper > 0.5) ? side * 0.28 : side;
    vBladeRand = hashToFloat(h17);
    vTipSpecFlag = tipSpec ? 1.0 : 0.0;
    vIsShadow = 0.0;
  }

  vec2 subPos = (finalPos - uUvRect.xy) / uUvRect.zw;
  gl_Position = vec4(subPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const GRASS_MAX_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform float uMaxSubsurface;
uniform float uMaxLeafVeins;
uniform float uTipSpecular;

in vec3 vColBase;
in vec3 vColMid;
in vec3 vColTip;
in vec4 vShadowCol;
in float vAlong;
in float vAcross;
in float vIsShadow;
in float vSunDot;
in float vCrossLight;
in float vBladeRand;
in float vTipSpecFlag;

out vec4 outColor;

void main() {
  float fw = min(0.42, fwidth(vAcross));
  if (vIsShadow > 0.5) {
    // Penumbra widens softly from root to tip
    float feather = mix(0.58, 0.25, vAlong);
    float edge = 1.0 - smoothstep(feather, 1.06, abs(vAcross));
    float a = vShadowCol.a * mix(0.52, 1.0, edge) * (1.0 - vAlong * 0.22);
    outColor = vec4(vShadowCol.rgb * a, a);
    return;
  }

  float aa = 1.0 - smoothstep(1.0 - fw * 0.78, 1.0 + fw * 0.22, abs(vAcross));
  if (aa < 0.01) discard;

  // Smooth continuous root → mid → tip botanical gradient
  vec3 col = vAlong < 0.5
    ? mix(vColBase, vColMid, smoothstep(0.0, 0.5, vAlong))
    : mix(vColMid, vColTip, smoothstep(0.5, 1.0, vAlong));

  // Root sheath micro-occlusion near soil attachment
  col *= mix(0.84, 1.0, smoothstep(0.0, 0.16, vAlong));

  // Botanical V-fold cross-section, raised central midrib & fine parallel leaf veins
  if (uMaxLeafVeins > 0.01) {
    float absA = abs(vAcross);
    // Raised central keel / midrib highlight
    float midrib = exp(-absA * absA * 42.0);
    // Fine longitudinal vascular striations along leaf
    float veins = sin(absA * 22.0) * 0.5 + 0.5;
    // Directional V-fold tilt: sun-facing half of the folded blade is slightly brighter
    float halfFold = sign(vAcross) * vCrossLight * 0.11 * uMaxLeafVeins;
    float microStruct = 1.0 + halfFold + midrib * 0.11 * uMaxLeafVeins + (veins - 0.5) * 0.065 * uMaxLeafVeins;
    col *= microStruct;

    // Subtle organic sun-dried micro-tip fraying on ~18% of blades
    if (vBladeRand > 0.82 && vAlong > 0.82) {
      float dryTip = smoothstep(0.82, 0.99, vAlong) * uMaxLeafVeins * 0.55;
      col = mix(col, vec3(0.56, 0.50, 0.24), dryTip);
    }
  } else {
    col *= 1.0 + (1.0 - abs(vAcross)) * 0.045;
  }

  // Backlit subsurface scattering (warm translucent sunlight glowing through thin upper leaf edges)
  if (uMaxSubsurface > 0.01) {
    float thinness = smoothstep(0.22, 0.95, vAlong) * (0.55 + 0.45 * abs(vAcross));
    float sssPower = (0.35 + 0.65 * vSunDot) * thinness * uMaxSubsurface;
    vec3 sssTint = vec3(0.24, 0.34, 0.04);
    col += col * sssTint * sssPower * 1.45 + vec3(0.05, 0.08, 0.01) * sssPower;
  }

  // Anisotropic cuticle grazing sheen + delicate morning dew glints on upper tips
  if (uTipSpecular > 0.01) {
    float ridgeD = (vAlong - 0.72) * 3.8;
    float ridge = exp(-(ridgeD * ridgeD)) * (0.4 + 0.6 * (1.0 - abs(vAcross)));
    float specAmt = uTipSpecular * (0.14 + 0.26 * vTipSpecFlag) * ridge * (0.4 + 0.6 * vSunDot);
    col += vec3(specAmt * 0.92, specAmt * 1.0, specAmt * 0.66);

    // Occasional crisp micro-dew highlight droplet on upper-canopy tips
    if (vTipSpecFlag > 0.5 && vBladeRand < 0.16) {
      float dewDist = length(vec2((vAlong - 0.86) * 8.0, vAcross * 1.4));
      float dew = smoothstep(0.55, 0.10, dewDist) * uTipSpecular * 0.42;
      col += vec3(dew * 0.95, dew * 1.0, dew * 0.88);
    }
  }

  col = clamp(col, 0.0, 1.0);
  outColor = vec4(col * aa, aa);
}
`;

// =========================================================================
// PASS 3C: LOW (PIXEL ART) & MEDIUM (PAINTERLY OIL) 2-SEGMENT GRASS (21 Verts)
// Fast, expressive, stylistically distinct while anchored to the exact same
// tuft grid, terrain heightmap, wind flow, and base colors!
// =========================================================================
const GRASS_STYLIZED_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTerrain;
uniform vec4 uUvRect;
uniform int uLod; // 0 = Low Pixel Art, 1 = Medium Painterly Oil
uniform float uPixelGridRes;
uniform float uPixelCluster;
uniform float uOilBrushScale;

uniform uint uSeed;
uniform uint uInstanceOffset;
uniform uint uSliceIndex;
uniform bool uTile;
uniform float uWrapMargin;

uniform float uSliceZ;
uniform float uTBase;
uniform float uTMid;
uniform float uTTip;
uniform float uLenMul;
uniform float uWMul;
uniform float uShadowAlpha;
uniform bool uIsUpperLayer;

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
out float vAlong;
out float vIsShadow;
out float vBladeRand;

${GLSL_NOISE_LIB}
${GLSL_GRASS_SHARED}

void main() {
  vColor = vec4(0.0);
  vAcross = 0.0;
  vAlong = 0.0;
  vIsShadow = 0.0;
  vBladeRand = 0.0;

  // 9 shadow verts (1 quad + 1 tip tri) + 12 blade verts (2 quads) = 21 verts
  int vid = gl_VertexID;
  bool isShadow = vid < 9;

  if (isShadow && uShadowAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vIsShadow = 1.0;
    return;
  }

  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint bladeId = (rawInst / wrapCount) + uInstanceOffset;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
  vec2 wrapOffset = getWrapOffset(wrapIdx);

  uint baseHash = pcgHash(bladeId * 1664525u + uSliceIndex * 1013904223u + uSeed * 747796405u);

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

  // In Low Pixel Art, stronger cluster cohesion creates readable iconic pixel-art tufts
  float effectiveTuftProb = uLod == 0 ? mix(uTuftProb, min(1.0, uTuftProb + 0.25), uPixelCluster) : uTuftProb;
  float effectiveRadMax = uLod == 0 ? uTuftRadMax * (1.0 - uPixelCluster * 0.42) : uTuftRadMax;

  if (rTuft < effectiveTuftProb) {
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
    float rDist = sqrt(rPosB) * effectiveRadMax;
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

  // Snap roots to pixel centers in Low mode for clean non-shimmering pixel placement
  if (uLod == 0) {
    pos = (floor(pos * uPixelGridRes) + 0.5) / uPixelGridRes;
  }

  vec2 root = pos + wrapOffset;
  if (root.x + uWrapMargin < uUvRect.x || root.x - uWrapMargin > uUvRect.x + uUvRect.z ||
      root.y + uWrapMargin < uUvRect.y || root.y - uWrapMargin > uUvRect.y + uUvRect.w) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec4 tData = texture(uTerrain, pos);
  if (uBareAmt > 0.001 && tData.a > 1.0 - uBareAmt * 0.86) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  if (uFlowStr > 0.001) {
    float fAng = fbm2(pos, uFlowFreq, 2, uTile, uSeed + 503u) * PI2 * 2.0;
    float fDiff = atan(sin(fAng - azimuth), cos(fAng - azimuth));
    azimuth += fDiff * uFlowStr;
  }

  if (uWindStr > 0.001) {
    float diff = atan(sin(uWindRad - azimuth), cos(uWindRad - azimuth));
    azimuth += diff * uWindStr * (1.0 - uChaos * 0.35);
  }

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

  uint h8  = pcgHash(baseHash + 8u);
  uint h9  = pcgHash(baseHash + 9u);
  uint h10 = pcgHash(baseHash + 10u);
  uint h11 = pcgHash(baseHash + 11u);
  uint h13 = pcgHash(baseHash + 13u);
  uint h14 = pcgHash(baseHash + 14u);
  uint h15 = pcgHash(baseHash + 15u);

  bool isSteep = hashToFloat(h7) < (0.18 + uUpright * 0.45);
  float inclDeg = isSteep
    ? (10.0 + hashToFloat(h8) * (20.0 + (1.0 - uUpright) * 18.0))
    : (24.0 + hashToFloat(h8) * (52.0 - uUpright * 24.0));
  inclDeg = min(82.0, inclDeg + uWindStr * 24.0 + terrainTiltBoost);
  float inclRad = inclDeg * 0.01745329252;

  float pxUnit = 1.0 / max(16.0, uPixelGridRes);
  float len3D = uLenBase * (1.0 + (hashToFloat(h9) - 0.5) * 1.2 * uLenVar) * uLenMul * localScale * terrainHeightScale;
  float projLen = max(0.0014, len3D * sin(inclRad));
  float tipHeightZ = len3D * cos(inclRad);
  float halfW = uWidthBase * (0.72 + hashToFloat(h10) * 0.58) * uWMul;

  if (uLod == 1) {
    // Medium Painterly Oil: confident, expressive wide oil-paint brushstrokes
    projLen *= 1.12 * (0.85 + 0.15 * uOilBrushScale);
    halfW *= 1.95 * uOilBrushScale;
  } else {
    // Low Pixel Art: guarantee blades stay visibly chunky & crisp relative to pixel grid!
    float chunkScale = 1.0 + uPixelCluster * 0.85;
    projLen = max(pxUnit * (1.6 + uPixelCluster * 1.3), projLen * (1.05 + uPixelCluster * 0.35));
    halfW = max(pxUnit * (0.58 + uPixelCluster * 0.34), halfW * 1.55 * chunkScale);
  }

  float curveAmt = (hashToFloat(h11) - 0.5) * 2.0 * uCurvBase * (isSteep ? 0.45 : 0.95);
  vec2 dir = vec2(cos(azimuth), sin(azimuth));
  vec2 perp = vec2(-dir.y, dir.x);
  float bend = projLen * curveAmt;

  vec2 p0 = root;
  vec2 p1 = root + dir * (projLen * 0.52) + perp * (bend * 0.42);
  vec2 p2 = root + dir * projLen + perp * bend;

  vec2 finalPos;
  vBladeRand = hashToFloat(h15);

  if (isShadow) {
    float shLen = tipHeightZ * uShadowScale * terrainShMul;
    if (uLod == 0) shLen = max(pxUnit * 1.1, shLen);
    vec2 s0 = p0 + uSunShadowDir * (shLen * 0.12);
    vec2 s1 = p1 + uSunShadowDir * (shLen * 0.55);
    vec2 s2 = p2 + uSunShadowDir * shLen;

    float sw = halfW * (uLod == 1 ? 1.18 : 1.02);
    vec2 sl0 = s0 + perp * sw;
    vec2 sr0 = s0 - perp * sw;
    vec2 sl1 = s1 + perp * (sw * 0.62);
    vec2 sr1 = s1 - perp * (sw * 0.62);

    if      (vid == 0) { finalPos = sl0; vAcross =  1.0; vAlong = 0.0; }
    else if (vid == 1) { finalPos = sl1; vAcross =  1.0; vAlong = 0.5; }
    else if (vid == 2) { finalPos = sr1; vAcross = -1.0; vAlong = 0.5; }
    else if (vid == 3) { finalPos = sl0; vAcross =  1.0; vAlong = 0.0; }
    else if (vid == 4) { finalPos = sr1; vAcross = -1.0; vAlong = 0.5; }
    else if (vid == 5) { finalPos = sr0; vAcross = -1.0; vAlong = 0.0; }
    else if (vid == 6) { finalPos = sl1; vAcross =  1.0; vAlong = 0.5; }
    else if (vid == 7) { finalPos = s2;  vAcross =  0.0; vAlong = 1.0; }
    else               { finalPos = sr1; vAcross = -1.0; vAlong = 0.5; }

    // Painterly oil shadows carry a rich cool teal-forest shadow temperature
    vec3 shCol = uLod == 1
      ? vec3(7.0 / 255.0, 18.0 / 255.0, 14.0 / 255.0)
      : vec3(5.0 / 255.0, 12.0 / 255.0, 6.0 / 255.0);
    vColor = vec4(shCol, uShadowAlpha);
    vIsShadow = 1.0;
  } else {
    float vr = hashToFloat(h13);
    int variant = vr < uDryProb ? 2 : (vr < uEmProb ? 1 : 0);
    float warmth = localTint + (hashToFloat(h14) - 0.5) * 0.85;
    float jit = (vBladeRand - 0.5) * 0.08;
    bool tipSpec = uIsUpperLayer && (hashToFloat(pcgHash(baseHash + 16u)) < 0.35);

    vec3 colBase = evalNeutralBladeColor(uTBase + jit * 0.5, warmth, variant, terrainShadeMul, false, uColorVar, uTipSpecular);
    vec3 colMid  = evalNeutralBladeColor(uTMid  + jit, warmth, variant, terrainShadeMul, false, uColorVar, uTipSpecular);
    vec3 colTip  = evalNeutralBladeColor(uTTip  + jit + (isSteep ? 0.03 : 0.0), warmth + 0.10, variant, terrainShadeMul, tipSpec, uColorVar, uTipSpecular);

    // Painterly oil: slightly richer cool-shadow / warm-sunlit chroma split
    if (uLod == 1) {
      colBase *= vec3(0.92, 1.02, 1.12);
      colTip  *= vec3(1.06, 1.03, 0.92);
    }

    float w0 = halfW;
    float w1 = halfW * (uLod == 0 ? 0.72 : (0.76 - uTipTaper * 0.14));
    float w2 = halfW * (uLod == 0 ? 0.22 : (1.0 - uTipTaper) * 0.45);

    vec2 bl0 = p0 + perp * w0;
    vec2 br0 = p0 - perp * w0;
    vec2 bl1 = p1 + perp * w1;
    vec2 br1 = p1 - perp * w1;
    vec2 bl2 = p2 + perp * w2;
    vec2 br2 = p2 - perp * w2;

    int bvid = vid - 9;
    vec3 segCol;

    if      (bvid == 0)  { finalPos = bl0; vAcross =  1.0; vAlong = 0.0; segCol = colBase; }
    else if (bvid == 1)  { finalPos = bl1; vAcross =  1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 2)  { finalPos = br1; vAcross = -1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 3)  { finalPos = bl0; vAcross =  1.0; vAlong = 0.0; segCol = colBase; }
    else if (bvid == 4)  { finalPos = br1; vAcross = -1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 5)  { finalPos = br0; vAcross = -1.0; vAlong = 0.0; segCol = colBase; }
    else if (bvid == 6)  { finalPos = bl1; vAcross =  1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 7)  { finalPos = bl2; vAcross =  0.3; vAlong = 1.0; segCol = colTip; }
    else if (bvid == 8)  { finalPos = br2; vAcross = -0.3; vAlong = 1.0; segCol = colTip; }
    else if (bvid == 9)  { finalPos = bl1; vAcross =  1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 10) { finalPos = br2; vAcross = -0.3; vAlong = 1.0; segCol = colTip; }
    else                 { finalPos = br1; vAcross = -1.0; vAlong = 0.5; segCol = colMid; }

    vColor = vec4(clamp(segCol, 0.0, 1.0), 1.0);
    vIsShadow = 0.0;
  }

  vec2 subPos = (finalPos - uUvRect.xy) / uUvRect.zw;
  gl_Position = vec4(subPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const GRASS_STYLIZED_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform int uLod; // 0 = Low Pixel Art, 1 = Medium Painterly Oil

in vec4 vColor;
in float vAcross;
in float vAlong;
in float vIsShadow;
in float vBladeRand;

out vec4 outColor;

void main() {
  if (uLod == 0) {
    // Low Pixel Art: razor-crisp hard pixel alpha with zero muddy AA feathering!
    if (vIsShadow > 0.5) {
      if (abs(vAcross) > 0.92) discard;
      float a = vColor.a;
      outColor = vec4(vColor.rgb * a, a);
    } else {
      if (abs(vAcross) > 0.96) discard;
      // Subtle crisp center highlight pixel
      float centerPop = abs(vAcross) < 0.35 ? 1.05 : 0.97;
      vec3 col = clamp(vColor.rgb * centerPop, 0.0, 1.0);
      outColor = vec4(col, 1.0);
    }
    return;
  }

  // Medium Painterly Oil: tactile loaded-brush hog-bristle grooves + dry-brush tip taper
  float a = vColor.a;
  float fw = min(0.45, fwidth(vAcross));
  if (vIsShadow > 0.5) {
    float edge = 1.0 - smoothstep(0.35, 1.05, abs(vAcross));
    a *= mix(0.45, 1.0, edge);
    outColor = vec4(vColor.rgb * a, a);
    return;
  }

  // Bristle hair streak modulation along stroke width
  float bristleA = sin((vAcross * 9.5 + vBladeRand * 12.0));
  float bristleB = sin((vAcross * 19.0 - vBladeRand * 7.0 + vAlong * 1.5));
  float bristle = bristleA * 0.65 + bristleB * 0.35;

  // Soft painterly brush edge with dry-brush breakup at very tip
  float edgeWidth = 0.84 - max(0.0, vAlong - 0.72) * 0.35;
  float brushEdge = 1.0 - smoothstep(edgeWidth - fw, 1.02 + bristle * 0.08, abs(vAcross));
  float dryTip = 1.0 - smoothstep(0.86, 1.02, vAlong - bristle * 0.06);
  float finalA = a * brushEdge * mix(0.82, 1.0, dryTip);
  if (finalA < 0.04) discard;

  // Thick oil paint ridge highlight along bristles
  float paintBody = 1.0 + bristle * 0.065 + (1.0 - abs(vAcross)) * 0.05;
  vec3 col = clamp(vColor.rgb * paintBody, 0.0, 1.0);
  outColor = vec4(col * finalA, finalA);
}
`;

// =========================================================================
// PASS 4: CLOVER & WILDFLOWER FLECKS (All 4 LODs — Pixel, Oil, High, Max)
// =========================================================================
const CLOVER_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTerrain;
uniform vec4 uUvRect;
uniform int uLod;
uniform float uPixelGridRes;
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
${GLSL_GRASS_SHARED}

void main() {
  vLocal = vec2(0.0);
  vAngle = 0.0;
  vColor = vec4(0.0);
  vIsFlower = 0.0;

  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint cid = rawInst / wrapCount;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
  vec2 wrapOffset = getWrapOffset(wrapIdx);

  uint baseH = pcgHash(cid * 2246822519u + (uSeed + 4127u) * 3266489917u);

  vec2 pos = vec2(hashToFloat(pcgHash(baseH + 1u)), hashToFloat(pcgHash(baseH + 2u)));
  float r = (2.2 + hashToFloat(pcgHash(baseH + 3u)) * 2.2) * uScaleFactor / 1024.0;
  if (uLod == 0) {
    float pxUnit = 1.0 / max(16.0, uPixelGridRes);
    pos = (floor(pos * uPixelGridRes) + 0.5) / uPixelGridRes;
    r = max(pxUnit * 1.15, r * 1.35);
  } else if (uLod == 1) {
    r *= 1.35;
  }

  float margin = r * 2.4;
  vec2 centerPos = pos + wrapOffset;
  if (centerPos.x + margin < uUvRect.x || centerPos.x - margin > uUvRect.x + uUvRect.z ||
      centerPos.y + margin < uUvRect.y || centerPos.y - margin > uUvRect.y + uUvRect.w) {
    gl_Position = vec4(2.0);
    return;
  }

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
  bool isFlower = hashToFloat(pcgHash(baseH + 5u)) < 0.16;
  vIsFlower = isFlower ? 1.0 : 0.0;

  if (isFlower) {
    // Occasional buttercup yellow or warm white daisy blossom in Max/Medium
    float flowerHue = hashToFloat(pcgHash(baseH + 7u));
    vec3 baseF = (uLod == 3 || uLod == 1) && flowerHue > 0.68
      ? vec3(244.0, 218.0, 96.0)
      : vec3(234.0, 238.0, 210.0);
    vec3 fc = baseF * shadeMul / 255.0;
    vColor = vec4(clamp(fc, 0.0, 1.0), 0.92);
  } else {
    float tint = (hashToFloat(pcgHash(baseH + 6u)) - 0.5) * 16.0;
    vec3 lc = vec3(68.0 + tint, 122.0 + tint * 0.6, 44.0) * shadeMul / 255.0;
    vColor = vec4(clamp(lc, 0.0, 1.0), 0.96);
  }

  vec2 corner;
  int vid = gl_VertexID;
  if      (vid == 0) corner = vec2(-1.45, -1.45);
  else if (vid == 1) corner = vec2( 1.45, -1.45);
  else if (vid == 2) corner = vec2( 1.45,  1.45);
  else if (vid == 3) corner = vec2(-1.45, -1.45);
  else if (vid == 4) corner = vec2( 1.45,  1.45);
  else               corner = vec2(-1.45,  1.45);

  vLocal = corner;
  vec2 p = centerPos + corner * r;
  vec2 subPos = (p - uUvRect.xy) / uUvRect.zw;
  gl_Position = vec4(subPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const CLOVER_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform int uLod;

in vec2 vLocal;
in float vAngle;
in vec4 vColor;
in float vIsFlower;
out vec4 outColor;

void main() {
  // Low Pixel Art: clean pixel-crisp cross flower or 3-dot clover silhouette
  if (uLod == 0) {
    float r = length(vLocal);
    if (vIsFlower > 0.5) {
      bool crossMask = (abs(vLocal.x) < 0.45 && abs(vLocal.y) < 1.05) || (abs(vLocal.y) < 0.45 && abs(vLocal.x) < 1.05);
      if (!crossMask) discard;
      vec3 col = r < 0.42 ? vec3(0.95, 0.80, 0.22) : vColor.rgb;
      outColor = vec4(col, 1.0);
    } else {
      if (r > 0.92) discard;
      outColor = vec4(vColor.rgb, 1.0);
    }
    return;
  }

  float dMin = 999.0;
  float leafletR = vIsFlower > 0.5 ? 0.48 : 0.56;
  float offsetR = vIsFlower > 0.5 ? 0.52 : 0.70;
  int petals = vIsFlower > 0.5 ? 5 : 3;
  float stepAng = 6.2831853 / float(petals);
  float chevronMark = 0.0;

  for (int k = 0; k < 5; k++) {
    if (k >= petals) break;
    float a = vAngle + float(k) * stepAng;
    vec2 dir = vec2(cos(a), sin(a));
    vec2 center = dir * offsetR;
    vec2 rel = vLocal - center;
    float d = length(rel) - leafletR;

    // Max LOD: heart-notched outer clover leaflet + pale botanical V-chevron marking!
    if (uLod == 3 && vIsFlower < 0.5) {
      vec2 notchPos = center + dir * (leafletR * 0.98);
      float notch = length(vLocal - notchPos) - leafletR * 0.26;
      d = max(d, -notch);
      float chevRing = abs(length(vLocal - center * 0.65) - leafletR * 0.52);
      chevronMark = max(chevronMark, 1.0 - smoothstep(0.02, 0.11, chevRing));
    }
    dMin = min(dMin, d);
  }

  if (vIsFlower > 0.5) {
    dMin = min(dMin, length(vLocal) - 0.34);
  }

  float fw = max(0.02, fwidth(dMin));
  float mask = 1.0 - smoothstep(-fw, fw, dMin);
  if (mask < 0.01) discard;

  vec3 col = vColor.rgb;
  if (vIsFlower > 0.5) {
    float core = 1.0 - smoothstep(0.18, 0.34, length(vLocal));
    col = mix(col, vec3(0.92, 0.78, 0.24), core);
    if (uLod == 3) {
      float petalShade = clamp(0.90 + length(vLocal) * 0.16, 0.86, 1.12);
      col *= petalShade;
    }
  } else {
    float edgeShade = clamp(1.0 + dMin * 0.45, 0.75, 1.08);
    col *= edgeShade;
    if (uLod == 3) {
      col = mix(col, min(vec3(1.0), col * 1.38 + vec3(0.06, 0.08, 0.04)), chevronMark * 0.42);
    }
  }

  float a = vColor.a * mask;
  outColor = vec4(col * a, a);
}
`;

// =========================================================================
// PASS 5: MULTI-LOD COMPOSITOR (Color Grading + Pixel Art + Oil Paint + Grid)
// =========================================================================
const COMPOSITE_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uGround;
uniform sampler2D uGrass;
uniform sampler2D uClover;

uniform int uLod; // 0 = Low Pixel Art, 1 = Medium Painterly Oil, 2 = High, 3 = Max
uniform vec4 uUvRect;
uniform float uWorkRes;

uniform float uHueShift;
uniform float uSaturation;
uniform float uBrightness;
uniform float uTipClamp;
uniform float uMacroShade;
uniform bool uTile;
uniform uint uSeed;

// Pixel Art uniforms (Low LOD)
uniform float uPixelGridRes;
uniform int uPixelPaletteStyle;
uniform float uPixelColors;
uniform float uPixelHueRamp;
uniform int uPixelDitherPattern;
uniform float uPixelDitherAmt;
uniform float uPixelOutline;
uniform float uPixelContrast;

// Painterly Oil uniforms (Medium LOD)
uniform float uOilBlend;
uniform float uOilImpasto;
uniform float uOilToneSteps;
uniform float uOilCanvasGrain;
uniform vec2 uSunDirXY;

uniform int uTileGrid;
uniform bool uShowSeams;
uniform float uCanvasSize;

${GLSL_NOISE_LIB}

mat3 buildHueMat(float deg) {
  float rad = deg * 0.01745329252;
  float cosA = cos(rad);
  float sinA = sin(rad);
  float k = 0.33333333;
  float sq = 0.57735027;
  return mat3(
    cosA + (1.0 - cosA) * k,         k * (1.0 - cosA) + sq * sinA,  k * (1.0 - cosA) - sq * sinA,
    k * (1.0 - cosA) - sq * sinA,    cosA + k * (1.0 - cosA),       k * (1.0 - cosA) + sq * sinA,
    k * (1.0 - cosA) + sq * sinA,    k * (1.0 - cosA) - sq * sinA,  cosA + k * (1.0 - cosA)
  );
}

vec3 rotateHueRGB(vec3 c, float deg) {
  if (abs(deg) < 0.01) return c;
  return buildHueMat(deg) * c;
}

vec3 gradeFoliage(vec3 rgb, mat3 hueMat, bool hasHue) {
  vec3 c = hasHue ? (hueMat * rgb) : rgb;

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

vec3 composeBasePixel(vec2 uv, mat3 hueMat, bool hasHue) {
  vec3 col = texture(uGround, uv).rgb;

  vec4 grass = texture(uGrass, uv);
  if (grass.a > 0.0005) {
    vec3 gRgb = grass.rgb / grass.a;
    float luma = dot(gRgb, vec3(0.299, 0.587, 0.114));
    vec3 graded = gradeFoliage(gRgb, hueMat, hasHue);
    vec3 finalGrass = mix(gRgb, graded, smoothstep(0.025, 0.08, luma));
    col = mix(col, finalGrass, clamp(grass.a, 0.0, 1.0));
  }

  vec4 clover = texture(uClover, uv);
  if (clover.a > 0.0005) {
    vec3 cRgb = clover.rgb / clover.a;
    vec3 gradedC = gradeFoliage(cRgb, hueMat, hasHue);
    col = mix(col, gradedC, clamp(clover.a, 0.0, 1.0));
  }

  return clamp(col, 0.0, 1.0);
}

vec3 applyMacroShade(vec3 col, vec2 uv) {
  if (uMacroShade > 0.001) {
    vec2 worldUv = uUvRect.xy + uv * uUvRect.zw;
    float cloud = fbm2(worldUv + vec2(0.37, 0.19), 3.0, 2, uTile, uSeed + 503u);
    col *= 1.0 - uMacroShade * 0.50 * (1.0 - cloud);
  }
  return clamp(col, 0.0, 1.0);
}

float bayer4x4(ivec2 p) {
  int x = p.x & 3;
  int y = p.y & 3;
  int idx = y * 4 + x;
  if (idx == 0)  return  0.0 / 16.0;
  if (idx == 1)  return  8.0 / 16.0;
  if (idx == 2)  return  2.0 / 16.0;
  if (idx == 3)  return 10.0 / 16.0;
  if (idx == 4)  return 12.0 / 16.0;
  if (idx == 5)  return  4.0 / 16.0;
  if (idx == 6)  return 14.0 / 16.0;
  if (idx == 7)  return  6.0 / 16.0;
  if (idx == 8)  return  3.0 / 16.0;
  if (idx == 9)  return 11.0 / 16.0;
  if (idx == 10) return  1.0 / 16.0;
  if (idx == 11) return  9.0 / 16.0;
  if (idx == 12) return 15.0 / 16.0;
  if (idx == 13) return  7.0 / 16.0;
  if (idx == 14) return 13.0 / 16.0;
  return 5.0 / 16.0;
}

float evalDither(ivec2 px, int pattern) {
  if (pattern == 1) return bayer4x4(px) - 0.5;
  if (pattern == 2) {
    int i = ((px.y & 1) << 1) | (px.x & 1);
    float b = (i == 0) ? 0.0 : (i == 1 ? 0.5 : (i == 2 ? 0.75 : 0.25));
    return b - 0.375;
  }
  if (pattern == 3) {
    return (((px.x + px.y) & 1) == 0) ? 0.35 : -0.35;
  }
  return 0.0;
}

vec3 applyPixelPaletteStyle(vec3 c, float lum, int style) {
  // Style 0: Natural (preserve true grass/soil hues)
  if (style == 0) return c;

  // Style 1: 16-Bit RPG (lush SNES/GBA emerald-olive meadow with cool teal shadows & warm golden tips)
  if (style == 1) {
    vec3 rpgDark  = vec3(0.07, 0.16, 0.14);
    vec3 rpgMid   = vec3(0.18, 0.44, 0.18);
    vec3 rpgLight = vec3(0.56, 0.78, 0.24);
    vec3 ramp = lum < 0.5
      ? mix(rpgDark, rpgMid, lum * 2.0)
      : mix(rpgMid, rpgLight, (lum - 0.5) * 2.0);
    // Preserve warm dirt / bright wildflower accents while harmonizing foliage
    float greenness = clamp((c.g - max(c.r, c.b)) * 4.5 + 0.55, 0.25, 1.0);
    return mix(c, ramp, greenness * 0.62);
  }

  // Style 2: Game Boy (classic 4-tone olive-jade handheld palette, tinted gently by user Hue Shift)
  if (style == 2) {
    vec3 gb0 = vec3(0.06, 0.22, 0.06);
    vec3 gb1 = vec3(0.19, 0.38, 0.19);
    vec3 gb2 = vec3(0.55, 0.67, 0.06);
    vec3 gb3 = vec3(0.61, 0.74, 0.06);
    vec3 outGb = lum < 0.33
      ? mix(gb0, gb1, lum / 0.33)
      : (lum < 0.68 ? mix(gb1, gb2, (lum - 0.33) / 0.35) : mix(gb2, gb3, (lum - 0.68) / 0.32));
    return clamp(rotateHueRGB(outGb, uHueShift * 0.65), 0.0, 1.0);
  }

  // Style 3: PICO-8 Vivid (high-character indie fantasy teal-green + deep blue shadow)
  if (style == 3) {
    vec3 p0 = vec3(0.11, 0.17, 0.32);
    vec3 p1 = vec3(0.00, 0.53, 0.32);
    vec3 p2 = vec3(0.00, 0.89, 0.21);
    vec3 p3 = vec3(1.00, 0.93, 0.15);
    vec3 ramp = lum < 0.34
      ? mix(p0, p1, lum / 0.34)
      : (lum < 0.75 ? mix(p1, p2, (lum - 0.34) / 0.41) : mix(p2, p3, (lum - 0.75) / 0.25));
    float greenness = clamp((c.g - c.r * 0.8) * 3.2 + 0.45, 0.2, 1.0);
    return mix(c, ramp, greenness * 0.72);
  }

  // Style 4: Autumn Retro (warm olive, golden wheat, russet shadow)
  vec3 a0 = vec3(0.16, 0.12, 0.08);
  vec3 a1 = vec3(0.42, 0.38, 0.12);
  vec3 a2 = vec3(0.76, 0.58, 0.18);
  vec3 a3 = vec3(0.92, 0.82, 0.36);
  vec3 ramp = lum < 0.35
    ? mix(a0, a1, lum / 0.35)
    : (lum < 0.72 ? mix(a1, a2, (lum - 0.35) / 0.37) : mix(a2, a3, (lum - 0.72) / 0.28));
  return mix(c, ramp, 0.68);
}

vec3 processPixelArt(vec2 uv, mat3 hueMat, bool hasHue) {
  float grid = max(16.0, uPixelGridRes);
  vec2 cellF = floor(uv * grid);
  ivec2 cellI = ivec2(cellF);
  vec2 snapUv = (cellF + 0.5) / grid;
  float stepUv = 1.0 / grid;

  vec3 col = composeBasePixel(snapUv, hueMat, hasHue);

  // Sel-out Tuft Outline: darken shadow-edge pixels adjacent to brighter sunlit tuft pixels
  if (uPixelOutline > 0.01) {
    float cLum = dot(col, vec3(0.299, 0.587, 0.114));
    vec2 uvU = uTile ? fract(snapUv + vec2(0.0, stepUv)) : clamp(snapUv + vec2(0.0, stepUv), 0.0, 1.0);
    vec2 uvD = uTile ? fract(snapUv - vec2(0.0, stepUv)) : clamp(snapUv - vec2(0.0, stepUv), 0.0, 1.0);
    vec2 uvL = uTile ? fract(snapUv - vec2(stepUv, 0.0)) : clamp(snapUv - vec2(stepUv, 0.0), 0.0, 1.0);
    vec2 uvR = uTile ? fract(snapUv + vec2(stepUv, 0.0)) : clamp(snapUv + vec2(stepUv, 0.0), 0.0, 1.0);

    float maxNeighborLum = max(
      max(dot(composeBasePixel(uvU, hueMat, hasHue), vec3(0.299, 0.587, 0.114)), dot(composeBasePixel(uvD, hueMat, hasHue), vec3(0.299, 0.587, 0.114))),
      max(dot(composeBasePixel(uvL, hueMat, hasHue), vec3(0.299, 0.587, 0.114)), dot(composeBasePixel(uvR, hueMat, hasHue), vec3(0.299, 0.587, 0.114)))
    );
    float edgeJump = maxNeighborLum - cLum;
    if (edgeJump > 0.075) {
      float outlineAmt = clamp((edgeJump - 0.075) * 4.2, 0.0, 1.0) * uPixelOutline;
      col *= 1.0 - outlineAmt * 0.52;
    }
  }

  col = applyMacroShade(col, snapUv);

  // Pixel Contrast S-curve
  if (uPixelContrast > 0.01) {
    float ctr = 1.0 + uPixelContrast * 0.72;
    col = clamp((col - 0.34) * ctr + 0.34, 0.0, 1.0);
  }

  // Ordered dithering before palette quantization
  float steps = max(2.0, uPixelColors - 1.0);
  float dither = 0.0;
  if (uPixelDitherPattern > 0 && uPixelDitherAmt > 0.01) {
    dither = evalDither(cellI, uPixelDitherPattern) * (uPixelDitherAmt * 0.85 / steps);
  }

  float lum = clamp(dot(col, vec3(0.299, 0.587, 0.114)) + dither, 0.0, 1.0);
  float qLum = floor(lum * steps + 0.5) / steps;

  // Classic Pixel Art Hue-Shift Ramp: dark shades shift cool (teal/indigo), bright tips shift warm (sunlit yellow)
  vec3 shifted = col;
  if (uPixelHueRamp > 0.01) {
    float shiftDeg = (0.45 - qLum) * 38.0 * uPixelHueRamp;
    shifted = rotateHueRGB(shifted, shiftDeg);
    // Boost saturation gently in mid-highlights for lively pixel-art clarity
    float sLum = dot(shifted, vec3(0.299, 0.587, 0.114));
    shifted = mix(vec3(sLum), shifted, 1.0 + uPixelHueRamp * 0.22);
  }

  // Apply quantized value step + per-channel palette snapping
  float baseLum = max(0.015, dot(shifted, vec3(0.299, 0.587, 0.114)));
  vec3 quantized = shifted * (qLum / baseLum);
  quantized = floor(clamp(quantized, 0.0, 1.0) * (steps + 1.0) + 0.5) / (steps + 1.0);

  // Palette style harmonization
  vec3 styled = applyPixelPaletteStyle(quantized, qLum, uPixelPaletteStyle);

  // Final crisp palette snap so unique colors stay cleanly bounded
  float finalSteps = max(3.0, uPixelColors);
  styled = floor(clamp(styled, 0.0, 1.0) * finalSteps + 0.5) / finalSteps;

  return clamp(styled, 0.0, 1.0);
}

vec3 sampleOilUv(vec2 uv, vec2 offset, mat3 hueMat, bool hasHue) {
  vec2 p = uv + offset;
  p = uTile ? fract(p) : clamp(p, 0.0, 1.0);
  return composeBasePixel(p, hueMat, hasHue);
}

vec3 processPainterlyOil(vec2 uv, mat3 hueMat, bool hasHue) {
  vec3 raw = composeBasePixel(uv, hueMat, hasHue);
  float texel = 1.0 / max(256.0, uWorkRes);
  // Resolution-independent brush filter radius (~2.4px at 1K, scaling cleanly to 4K)
  float rad = texel * max(1.0, uWorkRes / 420.0) * (0.55 + uOilBlend * 1.15);

  vec3 col = raw;
  vec3 cL = raw;
  vec3 cR = raw;
  vec3 cD = raw;
  vec3 cU = raw;

  // Deduplicated 9-tap 4-quadrant Kuwahara filter (exact 4-quadrant result with ~2x fewer texture taps!)
  if (uOilBlend > 0.01 || uOilImpasto > 0.01) {
    float axisRad = uOilBlend > 0.01 ? rad : (texel * max(1.0, uWorkRes / 512.0));
    cL = sampleOilUv(uv, vec2(-axisRad, 0.0), hueMat, hasHue);
    cR = sampleOilUv(uv, vec2( axisRad, 0.0), hueMat, hasHue);
    cD = sampleOilUv(uv, vec2(0.0, -axisRad), hueMat, hasHue);
    cU = sampleOilUv(uv, vec2(0.0,  axisRad), hueMat, hasHue);
  }

  if (uOilBlend > 0.01) {
    vec3 cLD = sampleOilUv(uv, vec2(-rad, -rad), hueMat, hasHue);
    vec3 cRD = sampleOilUv(uv, vec2( rad, -rad), hueMat, hasHue);
    vec3 cLU = sampleOilUv(uv, vec2(-rad,  rad), hueMat, hasHue);
    vec3 cRU = sampleOilUv(uv, vec2( rad,  rad), hueMat, hasHue);

    vec3 raw2 = raw * raw;
    vec3 cL2 = cL * cL;
    vec3 cR2 = cR * cR;
    vec3 cD2 = cD * cD;
    vec3 cU2 = cU * cU;

    vec3 m0 = (raw + cL + cD + cLD) * 0.25;
    vec3 m1 = (raw + cR + cD + cRD) * 0.25;
    vec3 m2 = (raw + cL + cU + cLU) * 0.25;
    vec3 m3 = (raw + cR + cU + cRU) * 0.25;

    vec3 v0 = max(vec3(0.0), (raw2 + cL2 + cD2 + cLD * cLD) * 0.25 - m0 * m0);
    vec3 v1 = max(vec3(0.0), (raw2 + cR2 + cD2 + cRD * cRD) * 0.25 - m1 * m1);
    vec3 v2 = max(vec3(0.0), (raw2 + cL2 + cU2 + cLU * cLU) * 0.25 - m2 * m2);
    vec3 v3 = max(vec3(0.0), (raw2 + cR2 + cU2 + cRU * cRU) * 0.25 - m3 * m3);

    float sig0 = v0.r + v0.g + v0.b;
    float sig1 = v1.r + v1.g + v1.b;
    float sig2 = v2.r + v2.g + v2.b;
    float sig3 = v3.r + v3.g + v3.b;

    vec3 bestMean = m0;
    float minSig = sig0;
    if (sig1 < minSig) { minSig = sig1; bestMean = m1; }
    if (sig2 < minSig) { minSig = sig2; bestMean = m2; }
    if (sig3 < minSig) { bestMean = m3; }

    col = mix(raw, bestMean, clamp(uOilBlend * 0.92, 0.0, 0.92));
  }

  col = applyMacroShade(col, uv);

  // Soft stylized anime/oil-paint tonal grouping + warm/cool color temperature
  if (uOilToneSteps > 0.01) {
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    float bands = mix(10.0, 4.5, uOilToneSteps);
    float stepped = (floor(lum * bands) + smoothstep(0.32, 0.68, fract(lum * bands))) / bands;
    float targetLum = mix(lum, stepped, uOilToneSteps * 0.68);
    col *= targetLum / max(0.015, lum);

    // Subtle Ghibli/oil-paint shadow coolness & sunny highlight warmth
    float shadowAmt = clamp(1.0 - lum * 2.1, 0.0, 1.0) * uOilToneSteps;
    float hiAmt = clamp((lum - 0.45) * 1.8, 0.0, 1.0) * uOilToneSteps;
    col += vec3(-0.025, 0.008, 0.038) * shadowAmt;
    col += vec3(0.032, 0.024, -0.018) * hiAmt;
  }

  // Impasto paint ridge relief along sun direction (reuses axis neighbors — zero extra texture fetches!)
  if (uOilImpasto > 0.01) {
    vec2 sunN = normalize(uSunDirXY + vec2(0.0001));
    float lL = dot(cL, vec3(0.299, 0.587, 0.114));
    float lR = dot(cR, vec3(0.299, 0.587, 0.114));
    float lD = dot(cD, vec3(0.299, 0.587, 0.114));
    float lU = dot(cU, vec3(0.299, 0.587, 0.114));
    float dirGrad = (lR - lL) * sunN.x + (lU - lD) * sunN.y;
    float ridge = clamp(dirGrad * 3.0, -0.35, 0.35);
    col *= 1.0 + ridge * uOilImpasto * 0.55;
  }

  // Subtle woven linen canvas tooth (tile-safe integer frequency!)
  if (uOilCanvasGrain > 0.01) {
    vec2 worldUv = uUvRect.xy + uv * uUvRect.zw;
    float freq = 144.0;
    float warp = sin(worldUv.x * 6.2831853 * freq);
    float weft = sin(worldUv.y * 6.2831853 * freq);
    float weave = (warp * 0.5 + weft * 0.5 + warp * weft * 0.35) * 0.5;
    col *= 1.0 + weave * uOilCanvasGrain * 0.085;
  }

  return clamp(col, 0.0, 1.0);
}

void main() {
  float g = float(max(1, uTileGrid));
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : vUv;
  bool hasHue = abs(uHueShift) >= 0.01;
  mat3 hueMat = hasHue ? buildHueMat(uHueShift) : mat3(1.0);

  vec3 col;
  if (uLod == 0) {
    col = processPixelArt(uv, hueMat, hasHue);
  } else if (uLod == 1) {
    col = processPainterlyOil(uv, hueMat, hasHue);
  } else {
    col = applyMacroShade(composeBasePixel(uv, hueMat, hasHue), uv);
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
  wrapMode: number,
  filterMode: number
): RenderTarget {
  const tex = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!tex || !fbo) throw new Error('Failed to allocate GPU framebuffer');

  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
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
// MAIN WEBGL2 MULTI-LOD GRASS ENGINE
// =========================================================================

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

export class WebGLGrassEngine {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private maxTextureSize: number;
  private emptyVao: WebGLVertexArrayObject | null;

  private terrainProg: WebGLProgram;
  private groundProg: WebGLProgram;
  private grassProgHigh: WebGLProgram;
  private grassProgMax: WebGLProgram;
  private grassProgStylized: WebGLProgram;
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
  private currentLod: DetailLevel = 'high';
  private currentFilterNearest = false;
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
    // Cap live preview FBOs safely at 4096px; 8K exports use seamless quadrant stitching!
    this.maxTextureSize = Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE) as number);
    this.emptyVao = gl.createVertexArray();

    this.terrainProg = createProgram(gl, FULLSCREEN_VS, TERRAIN_FS);
    this.groundProg = createProgram(gl, FULLSCREEN_VS, GROUND_FS);
    this.grassProgHigh = createProgram(gl, GRASS_HIGH_VS, GRASS_HIGH_FS);
    this.grassProgMax = createProgram(gl, GRASS_MAX_VS, GRASS_MAX_FS);
    this.grassProgStylized = createProgram(gl, GRASS_STYLIZED_VS, GRASS_STYLIZED_FS);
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

  public computeEffectivePixelGrid(resolution: TextureResolution, p: GrassParams): number {
    const scale = Math.max(1, Math.round(p.pixelSize));
    return Math.max(16, Math.round(resolution / scale));
  }

  private ensureTargets(workRes: number, tile: boolean, nearest: boolean): boolean {
    const gl = this.gl;
    const clampedRes = Math.max(16, Math.min(workRes, this.maxTextureSize));
    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    const filterMode = nearest ? gl.NEAREST : gl.LINEAR;
    let reallocated = false;

    if (!this.terrainRT) {
      this.terrainRT = createRenderTarget(gl, 512, wrapMode, gl.LINEAR);
      this.hasTerrain = false;
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
    }

    if (
      this.currentWorkRes !== clampedRes ||
      !this.groundRT ||
      !this.grassRT ||
      !this.cloverRT
    ) {
      deleteRenderTarget(gl, this.groundRT);
      deleteRenderTarget(gl, this.grassRT);
      deleteRenderTarget(gl, this.cloverRT);

      this.groundRT = createRenderTarget(gl, clampedRes, wrapMode, filterMode);
      this.grassRT = createRenderTarget(gl, clampedRes, wrapMode, filterMode);
      this.cloverRT = createRenderTarget(gl, clampedRes, wrapMode, filterMode);

      this.currentWorkRes = clampedRes;
      this.currentFilterNearest = nearest;
      this.hasGround = false;
      this.hasGrass = false;
      this.hasClover = false;
      reallocated = true;
    } else {
      for (const rt of [this.groundRT, this.grassRT, this.cloverRT]) {
        gl.bindTexture(gl.TEXTURE_2D, rt.tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
        if (this.currentFilterNearest !== nearest) {
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
        }
      }
      this.currentFilterNearest = nearest;
    }

    gl.bindTexture(gl.TEXTURE_2D, null);
    return reallocated;
  }

  private computeSunVectors(p: GrassParams) {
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

  private computeSlices(
    p: GrassParams,
    detailLevel: DetailLevel,
    pixelGridRes: number
  ): { slices: SliceSpec[]; totalBlades: number } {
    let numSlices = Math.round(p.depthSlices);
    let densityMul = 1.0;

    if (detailLevel === 'low') {
      // Scale blade count smartly to pixel grid so 32px-256px stays clean & legible (never noisy mud)
      numSlices = Math.max(3, Math.min(6, Math.round(numSlices * 0.5)));
      const gridFactor = Math.min(1.0, Math.pow(pixelGridRes / 256, 1.15));
      const simplifyMul = 1.0 - (p.pixelClusterSimplify / 100) * 0.58;
      densityMul = Math.max(0.018, 0.36 * gridFactor * simplifyMul);
    } else if (detailLevel === 'medium') {
      // Painterly oil: fewer, bolder brushstrokes for rapid iteration & expressive oil look
      numSlices = Math.max(4, Math.min(8, Math.round(numSlices * 0.65)));
      const brushComp = 1.0 / Math.max(0.75, p.oilBrushScale);
      densityMul = 0.44 * brushComp;
    } else if (detailLevel === 'max') {
      // Max botanical: denser depth stratification & fuller lush foliage
      numSlices = Math.min(22, Math.max(8, Math.round(numSlices * 1.45)));
      densityMul = 1.16;
    }

    const baseBladeTarget = Math.max(
      detailLevel === 'low' ? 140 : 1200,
      Math.round(220000 * (p.density / 100) * densityMul)
    );

    const slices: SliceSpec[] = [];
    let totalWeight = 0;
    for (let s = 0; s < numSlices; s++) {
      const z = (s + 0.5) / numSlices;
      totalWeight += 1.15 - z * 0.45;
    }

    const contrast = p.rootTipContrast / 100;
    const aoFactor = p.rootAO / 100;
    const shBaseAlpha =
      (p.shadowOpacity / 100) *
      (detailLevel === 'low' ? 0.46 : detailLevel === 'medium' ? 0.36 : 0.42);

    let totalBlades = 0;
    for (let s = 0; s < numSlices; s++) {
      const z = (s + 0.5) / numSlices;
      const w = 1.15 - z * 0.45;
      const count = Math.max(
        detailLevel === 'low' ? 24 : 80,
        Math.round(baseBladeTarget * (w / totalWeight))
      );
      totalBlades += count;

      const layerBaseT = Math.max(
        0.02,
        z * (0.62 + (1 - aoFactor) * 0.25) - aoFactor * 0.14
      );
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
        shadow:
          s === 0 ? 0 : shBaseAlpha * (0.45 + Math.sin(z * Math.PI) * 0.55),
      });
    }

    return { slices, totalBlades };
  }

  // -----------------------------------------------------------------------
  // PASS 1: Terrain Heightmap (512×512, <0.5ms)
  // -----------------------------------------------------------------------
  private renderTerrainPass(
    p: GrassParams,
    seed: number,
    tile: boolean,
    detailLevel: DetailLevel
  ): void {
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
    gl.uniform1f(
      this.getLoc(this.terrainProg, 'uMicro'),
      detailLevel === 'low' ? 0 : p.terrainMicroBump / 100
    );

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.hasTerrain = true;
  }

  // -----------------------------------------------------------------------
  // PASS 2: Ground / Soil / Pebbles / Thatch / Hill-Shading
  // -----------------------------------------------------------------------
  private renderGroundPass(
    p: GrassParams,
    seed: number,
    tile: boolean,
    detailLevel: DetailLevel,
    pixelGridRes: number,
    uvRect: [number, number, number, number] = [0, 0, 1, 1]
  ): void {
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

    gl.uniform4f(this.getLoc(this.groundProg, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1i(this.getLoc(this.groundProg, 'uLod'), lodToInt(detailLevel));
    gl.uniform1f(this.getLoc(this.groundProg, 'uPixelGridRes'), pixelGridRes);
    gl.uniform1ui(this.getLoc(this.groundProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.groundProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilBri'), p.soilBrightness / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilWarmth'), p.soilWarmth / 50);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilGrit'), p.soilGrit / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilMoisture'), p.soilMoisture / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uBareAmt'), p.bareSoil / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uReliefAmt'), combinedRelief);
    gl.uniform1f(this.getLoc(this.groundProg, 'uTerrainShadow'), p.terrainShadow / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uMaxThatch'), p.maxGroundThatch / 100);
    gl.uniform3f(this.getLoc(this.groundProg, 'uSunDir'), sunLx, sunLy, sunLz);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.hasGround = true;
  }

  // -----------------------------------------------------------------------
  // PASS 4: Clover & Wildflower Flecks
  // -----------------------------------------------------------------------
  private renderCloverPass(
    p: GrassParams,
    seed: number,
    tile: boolean,
    detailLevel: DetailLevel,
    pixelGridRes: number,
    uvRect: [number, number, number, number] = [0, 0, 1, 1]
  ): void {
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
    let cloverMul = 1.0;
    if (detailLevel === 'low') {
      cloverMul = Math.max(0.05, Math.min(0.65, pixelGridRes / 320));
    } else if (detailLevel === 'medium') {
      cloverMul = 0.65;
    } else if (detailLevel === 'max') {
      cloverMul = 1.15;
    }

    const cloverCount = Math.max(
      4,
      Math.round(baseBladeTarget * 0.24 * (p.cloverFlecks / 100) * 0.014 * cloverMul)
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

    gl.uniform4f(this.getLoc(this.cloverProg, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1i(this.getLoc(this.cloverProg, 'uLod'), lodToInt(detailLevel));
    gl.uniform1f(this.getLoc(this.cloverProg, 'uPixelGridRes'), pixelGridRes);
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

  private getGrassProgramForLod(detailLevel: DetailLevel): { prog: WebGLProgram; vertsPerInstance: number } {
    if (detailLevel === 'max') {
      return { prog: this.grassProgMax, vertsPerInstance: 69 };
    }
    if (detailLevel === 'high') {
      return { prog: this.grassProgHigh, vertsPerInstance: 33 };
    }
    return { prog: this.grassProgStylized, vertsPerInstance: 21 };
  }

  private bindGrassUniforms(
    prog: WebGLProgram,
    p: GrassParams,
    seed: number,
    tile: boolean,
    detailLevel: DetailLevel,
    pixelGridRes: number,
    uvRect: [number, number, number, number]
  ): void {
    const gl = this.gl;
    if (!this.grassRT || !this.terrainRT) return;

    const { sunLx, sunLy, sunLz, sunShX, sunShY, shadowScale } = this.computeSunVectors(p);
    const tuftCells = Math.max(8, Math.round(64 / p.grassScale));
    const tuftRadMax = (1 / tuftCells) * 0.58 * p.tuftSpread;
    const windRad = (-p.windDir * Math.PI) / 180;
    const flowFreq = Math.max(1, Math.round(3 * p.flowScale));
    const reliefAmt = this.getCombinedRelief(p);
    const heightCoupling =
      (p.heightGrassInfluence / 100) * Math.max(reliefAmt, p.terrainMicroBump / 200);
    const useTerrain = reliefAmt > 0.005 || p.terrainMicroBump > 0.5;

    const lenBaseUV = (16.5 * p.bladeLength * p.grassScale) / 1024;
    const widthBaseUV = (1.05 * p.bladeWidth * p.grassScale) / 1024;
    const lenVar = p.lengthVar / 100;

    let maxLenUV = lenBaseUV * (1 + 0.65 * lenVar) * 1.15 * 1.15 * 1.18;
    if (detailLevel === 'low') {
      maxLenUV = Math.max(maxLenUV * 1.4, (4.0 / Math.max(16, pixelGridRes)));
    } else if (detailLevel === 'medium') {
      maxLenUV *= 1.25 * Math.max(1, p.oilBrushScale);
    }
    const maxCurveMul = 1.0 + (p.bladeCurvature / 100) * 0.9 + (p.bladeSBend / 100) * 0.6;
    const maxShadowMul = p.shadowOpacity > 0 ? shadowScale * 1.55 : 0;
    const wrapMargin = Math.min(1.0, maxLenUV * (maxCurveMul + maxShadowMul) + widthBaseUV * 6);

    const dryProb = p.dryStrawMix / 100;
    const emProb = dryProb + p.emeraldMix / 100;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
    gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
    gl.uniform1i(this.getLoc(prog, 'uTerrain'), 0);

    gl.uniform4f(this.getLoc(prog, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1ui(this.getLoc(prog, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(prog, 'uTile'), tile ? 1 : 0);
    gl.uniform1f(this.getLoc(prog, 'uWrapMargin'), wrapMargin);

    gl.uniform1f(this.getLoc(prog, 'uTuftCells'), tuftCells);
    gl.uniform1f(this.getLoc(prog, 'uTuftProb'), p.tuftClustering / 100);
    gl.uniform1f(this.getLoc(prog, 'uTuftRadMax'), tuftRadMax);
    gl.uniform1f(this.getLoc(prog, 'uBareAmt'), p.bareSoil / 100);
    gl.uniform1f(this.getLoc(prog, 'uSplay'), p.radialSplay / 100);
    gl.uniform1f(this.getLoc(prog, 'uChaos'), p.dirChaos / 100);
    gl.uniform1f(this.getLoc(prog, 'uWindStr'), p.windStrength / 100);
    gl.uniform1f(this.getLoc(prog, 'uWindRad'), windRad);
    gl.uniform1f(this.getLoc(prog, 'uFlowStr'), p.organicFlow / 100);
    gl.uniform1f(this.getLoc(prog, 'uFlowFreq'), flowFreq);
    gl.uniform1f(this.getLoc(prog, 'uUpright'), p.uprightness / 100);
    gl.uniform1f(this.getLoc(prog, 'uLenBase'), lenBaseUV);
    gl.uniform1f(this.getLoc(prog, 'uLenVar'), lenVar);
    gl.uniform1f(this.getLoc(prog, 'uWidthBase'), widthBaseUV);
    gl.uniform1f(this.getLoc(prog, 'uTipTaper'), p.tipTaper / 100);
    gl.uniform1f(this.getLoc(prog, 'uCurvBase'), (p.bladeCurvature / 100) * 0.85);
    gl.uniform1f(this.getLoc(prog, 'uSBendBase'), (p.bladeSBend / 100) * 0.55);

    gl.uniform1f(this.getLoc(prog, 'uColorVar'), p.colorVar / 100);
    gl.uniform1f(this.getLoc(prog, 'uDryProb'), dryProb);
    gl.uniform1f(this.getLoc(prog, 'uEmProb'), emProb);
    gl.uniform1f(this.getLoc(prog, 'uTipSpecular'), p.tipSpecular / 100);
    gl.uniform3f(this.getLoc(prog, 'uSunDir'), sunLx, sunLy, sunLz);
    gl.uniform2f(this.getLoc(prog, 'uSunShadowDir'), sunShX, sunShY);
    gl.uniform1f(this.getLoc(prog, 'uShadowScale'), shadowScale);
    gl.uniform1f(this.getLoc(prog, 'uTerrainShadow'), p.terrainShadow / 100);
    gl.uniform1f(this.getLoc(prog, 'uHeightCoupling'), heightCoupling);
    gl.uniform1i(this.getLoc(prog, 'uUseTerrain'), useTerrain ? 1 : 0);

    if (detailLevel === 'max') {
      gl.uniform1f(this.getLoc(prog, 'uMaxSubsurface'), p.maxSubsurface / 100);
      gl.uniform1f(this.getLoc(prog, 'uMaxLeafVeins'), p.maxLeafVeins / 100);
    } else if (detailLevel === 'low' || detailLevel === 'medium') {
      gl.uniform1i(this.getLoc(prog, 'uLod'), lodToInt(detailLevel));
      gl.uniform1f(this.getLoc(prog, 'uPixelGridRes'), pixelGridRes);
      gl.uniform1f(this.getLoc(prog, 'uPixelCluster'), p.pixelClusterSimplify / 100);
      gl.uniform1f(this.getLoc(prog, 'uOilBrushScale'), p.oilBrushScale);
    }

    gl.bindVertexArray(this.emptyVao);
  }

  // -----------------------------------------------------------------------
  // PASS 5: <0.5ms Compositor + Grading + Pixel Art + Oil Paint + Grid
  // -----------------------------------------------------------------------
  public compositeToCanvas(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    view: RenderViewOptions,
    outputSize?: number,
    uvRect: [number, number, number, number] = [0, 0, 1, 1]
  ): void {
    if (this.disposed || this.gl.isContextLost() || !this.groundRT || !this.grassRT || !this.cloverRT) return;
    const gl = this.gl;

    let targetSize: number;
    if (outputSize !== undefined) {
      targetSize = Math.max(16, Math.min(outputSize, this.maxTextureSize));
    } else if (detailLevel === 'low') {
      // In Low mode, keep exact native resolution at 1×1, and scale up cleanly during 2×2..4×4 preview so tiles stay razor-sharp!
      targetSize =
        view.tileGrid > 1
          ? Math.min(this.maxTextureSize, Math.max(256, resolution * view.tileGrid))
          : Math.min(this.maxTextureSize, resolution);
    } else {
      targetSize = Math.max(256, Math.min(this.currentWorkRes, this.maxTextureSize));
    }

    if (this.canvas.width !== targetSize || this.canvas.height !== targetSize) {
      this.canvas.width = targetSize;
      this.canvas.height = targetSize;
    }

    const { sunLx, sunLy } = this.computeSunVectors(p);
    const pixelGridRes = this.computeEffectivePixelGrid(resolution, p);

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

    gl.uniform1i(this.getLoc(this.compositeProg, 'uLod'), lodToInt(detailLevel));
    gl.uniform4f(this.getLoc(this.compositeProg, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uWorkRes'), this.currentWorkRes);

    gl.uniform1f(this.getLoc(this.compositeProg, 'uHueShift'), p.hueShift);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uSaturation'), p.saturation / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uBrightness'), p.brightness / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uTipClamp'), p.tipClamp / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uMacroShade'), p.macroShade / 100);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1ui(this.getLoc(this.compositeProg, 'uSeed'), seed >>> 0);

    gl.uniform1f(this.getLoc(this.compositeProg, 'uPixelGridRes'), pixelGridRes);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uPixelPaletteStyle'), Math.round(p.pixelPaletteStyle));
    gl.uniform1f(this.getLoc(this.compositeProg, 'uPixelColors'), p.pixelPaletteColors);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uPixelHueRamp'), p.pixelHueRamp / 100);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uPixelDitherPattern'), Math.round(p.pixelDitherPattern));
    gl.uniform1f(this.getLoc(this.compositeProg, 'uPixelDitherAmt'), p.pixelDitherAmount / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uPixelOutline'), p.pixelOutline / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uPixelContrast'), p.pixelContrast / 100);

    gl.uniform1f(this.getLoc(this.compositeProg, 'uOilBlend'), p.oilBlend / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uOilImpasto'), p.oilImpasto / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uOilToneSteps'), p.oilToneSteps / 100);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uOilCanvasGrain'), p.oilCanvasGrain / 100);
    gl.uniform2f(this.getLoc(this.compositeProg, 'uSunDirXY'), sunLx, sunLy);

    gl.uniform1i(this.getLoc(this.compositeProg, 'uTileGrid'), view.tileGrid);
    gl.uniform1i(this.getLoc(this.compositeProg, 'uShowSeams'), view.showSeams ? 1 : 0);
    gl.uniform1f(this.getLoc(this.compositeProg, 'uCanvasSize'), targetSize);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // -----------------------------------------------------------------------
  // INCREMENTAL MULTI-LAYER ORCHESTRATOR
  // -----------------------------------------------------------------------
  public renderDirty(options: IncrementalRenderOptions): RenderHandle {
    if (this.disposed || this.gl.isContextLost()) return { cancel: () => {} };

    this.activeCancel?.();
    this.activeCancel = null;

    const {
      scope,
      detailLevel,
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
    const isLow = detailLevel === 'low';
    const pixelGridRes = this.computeEffectivePixelGrid(resolution, p);

    // Low mode renders FBOs at exact effective pixel grid; 8K previews smoothly up to maxTextureSize (4K)
    const desiredWorkRes = isLow
      ? Math.min(pixelGridRes, this.maxTextureSize)
      : Math.min(workResolution ?? resolution, this.maxTextureSize);

    const reallocated = this.ensureTargets(desiredWorkRes, tile, isLow);
    const lodChanged = detailLevel !== this.currentLod;
    const globalChanged =
      reallocated || seed !== this.currentSeed || tile !== this.currentTile || lodChanged;

    this.currentSeed = seed;
    this.currentTile = tile;
    this.currentLod = detailLevel;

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
      scope === 'grass';

    if (needTerrain) {
      this.renderTerrainPass(p, seed, tile, detailLevel);
    }
    if (needGround) {
      this.renderGroundPass(p, seed, tile, detailLevel, pixelGridRes);
    }
    if (needClover && !needGrass) {
      this.renderCloverPass(p, seed, tile, detailLevel, pixelGridRes);
    }

    if (!needGrass) {
      this.compositeToCanvas(detailLevel, p, resolution, seed, tile, view);
      onComplete?.(performance.now() - tStart, 0);
      return { cancel: () => {} };
    }

    const gl = this.gl;
    if (!this.grassRT || !this.terrainRT) return { cancel: () => {} };

    const { slices, totalBlades } = this.computeSlices(p, detailLevel, pixelGridRes);
    const { prog: grassProg, vertsPerInstance } = this.getGrassProgramForLod(detailLevel);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
    gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const fullUvRect: [number, number, number, number] = [0, 0, 1, 1];
    const locOffset = this.getLoc(grassProg, 'uInstanceOffset');
    const locSliceIdx = this.getLoc(grassProg, 'uSliceIndex');
    const locSliceZ = this.getLoc(grassProg, 'uSliceZ');
    const locTBase = this.getLoc(grassProg, 'uTBase');
    const locTMid = this.getLoc(grassProg, 'uTMid');
    const locTTip = this.getLoc(grassProg, 'uTTip');
    const locLenMul = this.getLoc(grassProg, 'uLenMul');
    const locWMul = this.getLoc(grassProg, 'uWMul');
    const locShadowA = this.getLoc(grassProg, 'uShadowAlpha');
    const locUpper = this.getLoc(grassProg, 'uIsUpperLayer');

    const wrapMultiplier = tile ? 9 : 1;
    // Budget GPU work by total vertex equivalents (accounting for 9x tile wrap AND 69-vert Max blades!)
    // so heavy Max/4K/Tiled renders stay silky smooth and NEVER trigger a GPU TDR timeout crash.
    const instWeight = wrapMultiplier * (vertsPerInstance / 33);
    const effectiveCost = totalBlades * instWeight;

    const costBudgetPerFrame =
      this.currentWorkRes >= 3072
        ? 52000
        : this.currentWorkRes >= 2048
          ? 92000
          : 145000;

    const bladesPerFrame = Math.max(
      1200,
      Math.floor(costBudgetPerFrame / instWeight)
    );
    const chunkSize = Math.max(
      600,
      Math.min(bladesPerFrame, Math.floor(42000 / instWeight))
    );

    const runSync =
      effectiveCost <= 150000 &&
      (this.currentWorkRes <= 1024 || detailLevel === 'low');

    if (runSync) {
      this.bindGrassUniforms(grassProg, p, seed, tile, detailLevel, pixelGridRes, fullUvRect);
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
          gl.drawArraysInstanced(gl.TRIANGLES, 0, vertsPerInstance, batch * wrapMultiplier);
        }
      }

      this.hasGrass = true;
      if (needClover) {
        this.renderCloverPass(p, seed, tile, detailLevel, pixelGridRes);
      }
      this.compositeToCanvas(detailLevel, p, resolution, seed, tile, view);
      onComplete?.(performance.now() - tStart, totalBlades);
      return { cancel: () => {} };
    }

    // Smooth vertex-budgeted RAF dispatch for heavy 2K/3K/4K/Max/Tiled renders so GPU never stalls
    let cancelled = false;
    let rafId = 0;
    let sliceIdx = 0;
    let instanceOffset = 0;
    let renderedBlades = 0;
    let frameTick = 0;

    const cancel = () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
      if (this.activeCancel === cancel) this.activeCancel = null;
    };
    this.activeCancel = cancel;

    const stepFrame = () => {
      if (cancelled || this.disposed || gl.isContextLost()) return;
      frameTick++;

      this.bindGrassUniforms(grassProg, p, seed, tile, detailLevel, pixelGridRes, fullUvRect);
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
        const batch = Math.min(remainingInSlice, Math.max(400, allowed));

        gl.uniform1ui(locOffset, instanceOffset >>> 0);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, vertsPerInstance, batch * wrapMultiplier);

        instanceOffset += batch;
        renderedBlades += batch;
        dispatchedThisFrame += batch;

        if (instanceOffset >= L.count) {
          sliceIdx++;
          instanceOffset = 0;
        }
      }

      if (sliceIdx < slices.length) {
        // Composite live progress cleanly (throttle heavy 4K Medium oil preview to every 3rd frame)
        const shouldComposite =
          detailLevel === 'medium' && this.currentWorkRes >= 3072
            ? frameTick % 3 === 1
            : true;
        if (shouldComposite) {
          this.compositeToCanvas(detailLevel, p, resolution, seed, tile, view);
        }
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
          this.renderCloverPass(p, seed, tile, detailLevel, pixelGridRes);
        }
        this.compositeToCanvas(detailLevel, p, resolution, seed, tile, view);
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
   * Capture a clean single-tile thumbnail synchronously, even while multi-tile preview is active.
   */
  public withSingleTileFrame<T>(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    fn: (canvas: HTMLCanvasElement) => T
  ): T {
    if (currentView.tileGrid > 1) {
      this.compositeToCanvas(
        detailLevel,
        p,
        resolution,
        seed,
        tile,
        { tileGrid: 1, showSeams: false },
        detailLevel === 'low' ? resolution : this.currentWorkRes
      );
      this.gl.finish();
    }
    const result = fn(this.canvas);
    if (currentView.tileGrid > 1) {
      this.compositeToCanvas(detailLevel, p, resolution, seed, tile, currentView);
    }
    return result;
  }

  /**
   * Export a clean single-tile PNG Blob asynchronously.
   * For 8K (8192×8192) or resolutions exceeding GPU maxTextureSize, renders seamless
   * GPU UV-quadrant tiles stitched onto an offscreen canvas so 8K export works reliably everywhere!
   */
  public async exportPNGBlob(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    onExportProgress?: (pct: number) => void
  ): Promise<Blob | null> {
    if (this.disposed || this.gl.isContextLost()) return null;

    // Seamless tiled GPU quadrant bake for 8K (or whenever target > maxTextureSize)
    if (resolution > this.maxTextureSize) {
      return this.exportTiledHighResPNG(
        detailLevel,
        p,
        resolution,
        seed,
        tile,
        currentView,
        onExportProgress
      );
    }

    const singleSize = detailLevel === 'low' ? resolution : this.currentWorkRes;
    if (currentView.tileGrid > 1 || this.canvas.width !== singleSize) {
      this.compositeToCanvas(
        detailLevel,
        p,
        resolution,
        seed,
        tile,
        { tileGrid: 1, showSeams: false },
        singleSize
      );
      this.gl.finish();
    }

    const blob = await new Promise<Blob | null>((resolve) => {
      if (this.canvas.toBlob) {
        this.canvas.toBlob((b) => resolve(b), 'image/png');
      } else {
        resolve(null);
      }
    });

    if (!this.disposed) {
      this.compositeToCanvas(detailLevel, p, resolution, seed, tile, currentView);
    }
    return blob;
  }

  private async exportTiledHighResPNG(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    onExportProgress?: (pct: number) => void
  ): Promise<Blob | null> {
    const gl = this.gl;
    const gridN = Math.ceil(resolution / this.maxTextureSize); // 2×2 for 8K on 4K GPU
    const tileRes = Math.round(resolution / gridN);
    const totalTiles = gridN * gridN;

    const stitchCanvas = document.createElement('canvas');
    stitchCanvas.width = resolution;
    stitchCanvas.height = resolution;
    const ctx = stitchCanvas.getContext('2d', { alpha: false });
    if (!ctx) return null;

    const prevWorkRes = this.currentWorkRes;
    const pixelGridRes = this.computeEffectivePixelGrid(resolution, p);
    this.ensureTargets(tileRes, tile, false);
    this.renderTerrainPass(p, seed, tile, detailLevel);

    const { slices } = this.computeSlices(p, detailLevel, pixelGridRes);
    const { prog: grassProg, vertsPerInstance } = this.getGrassProgramForLod(detailLevel);
    const locOffset = this.getLoc(grassProg, 'uInstanceOffset');
    const locSliceIdx = this.getLoc(grassProg, 'uSliceIndex');
    const locSliceZ = this.getLoc(grassProg, 'uSliceZ');
    const locTBase = this.getLoc(grassProg, 'uTBase');
    const locTMid = this.getLoc(grassProg, 'uTMid');
    const locTTip = this.getLoc(grassProg, 'uTTip');
    const locLenMul = this.getLoc(grassProg, 'uLenMul');
    const locWMul = this.getLoc(grassProg, 'uWMul');
    const locShadowA = this.getLoc(grassProg, 'uShadowAlpha');
    const locUpper = this.getLoc(grassProg, 'uIsUpperLayer');
    const wrapMultiplier = tile ? 9 : 1;
    const instWeight = wrapMultiplier * (vertsPerInstance / 33);
    const bladesPerFrame = Math.max(1200, Math.floor(52000 / instWeight));
    const chunkSize = Math.max(600, Math.min(bladesPerFrame, Math.floor(40000 / instWeight)));
    const totalBladesAllTiles = slices.reduce((sum, s) => sum + s.count, 0) * totalTiles;

    let completedBlades = 0;
    onExportProgress?.(2);

    // Row 0 on 2D canvas is TOP (v near 1.0); row gridN-1 is BOTTOM (v near 0.0)
    for (let row = 0; row < gridN; row++) {
      for (let col = 0; col < gridN; col++) {
        if (this.disposed || gl.isContextLost()) return null;

        const minU = col / gridN;
        const spanU = 1 / gridN;
        const minV = (gridN - 1 - row) / gridN;
        const spanV = 1 / gridN;
        const uvRect: [number, number, number, number] = [minU, minV, spanU, spanV];

        this.renderGroundPass(p, seed, tile, detailLevel, pixelGridRes, uvRect);

        if (this.grassRT) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
          gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
          gl.clearColor(0, 0, 0, 0);
          gl.clear(gl.COLOR_BUFFER_BIT);
        }

        let dispatchedSinceYield = 0;
        this.bindGrassUniforms(grassProg, p, seed, tile, detailLevel, pixelGridRes, uvRect);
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
            if (this.disposed || gl.isContextLost()) return null;
            const batch = Math.min(chunkSize, L.count - offset);
            gl.uniform1ui(locOffset, offset >>> 0);
            gl.drawArraysInstanced(gl.TRIANGLES, 0, vertsPerInstance, batch * wrapMultiplier);
            dispatchedSinceYield += batch;
            completedBlades += batch;

            if (dispatchedSinceYield >= bladesPerFrame) {
              gl.flush();
              dispatchedSinceYield = 0;
              const pct = Math.min(94, Math.max(2, Math.round((completedBlades / Math.max(1, totalBladesAllTiles)) * 92)));
              onExportProgress?.(pct);
              await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
              if (this.disposed || gl.isContextLost()) return null;
              this.bindGrassUniforms(grassProg, p, seed, tile, detailLevel, pixelGridRes, uvRect);
              gl.uniform1ui(locSliceIdx, s >>> 0);
              gl.uniform1f(locSliceZ, L.z);
              gl.uniform1f(locTBase, L.tBase);
              gl.uniform1f(locTMid, L.tMid);
              gl.uniform1f(locTTip, L.tTip);
              gl.uniform1f(locLenMul, L.lenMul);
              gl.uniform1f(locWMul, L.wMul);
              gl.uniform1f(locShadowA, L.shadow);
              gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);
            }
          }
        }

        this.renderCloverPass(p, seed, tile, detailLevel, pixelGridRes, uvRect);
        this.compositeToCanvas(
          detailLevel,
          p,
          resolution,
          seed,
          tile,
          { tileGrid: 1, showSeams: false },
          tileRes,
          uvRect
        );
        gl.finish();

        ctx.drawImage(this.canvas, col * tileRes, row * tileRes, tileRes, tileRes);
        await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      }
    }

    onExportProgress?.(98);
    const blob = await new Promise<Blob | null>((resolve) => {
      stitchCanvas.toBlob((b) => resolve(b), 'image/png');
    });

    // Invalidate cached FBOs (since they held the last quadrant) and restore full-tile viewport!
    this.hasGround = false;
    this.hasGrass = false;
    this.hasClover = false;
    if (!this.disposed) {
      await new Promise<void>((resolve) => {
        this.renderDirty({
          scope: 'all',
          detailLevel,
          params: p,
          resolution,
          workResolution: prevWorkRes || Math.min(resolution, this.maxTextureSize),
          seed,
          tile,
          view: currentView,
          onComplete: () => resolve(),
        });
      });
    }

    onExportProgress?.(100);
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
    gl.deleteProgram(this.grassProgHigh);
    gl.deleteProgram(this.grassProgMax);
    gl.deleteProgram(this.grassProgStylized);
    gl.deleteProgram(this.cloverProg);
    gl.deleteProgram(this.compositeProg);
    if (this.emptyVao) gl.deleteVertexArray(this.emptyVao);
    this.uniformCache.clear();
  }
}
