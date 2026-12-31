import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeftRight,
  Box,
  Download,
  Eraser,
  Grid2x2,
  Grid3x3,
  Layers,
  Paintbrush,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
} from 'lucide-react';
import { useMaterialLibrary } from '../context/MaterialLibraryContext';
import {
  PBR_MAP_CHANNELS,
  type PbrMapChannel,
  type TileGridSize,
} from '../engine/schema';
import type { PbrSnapshotSet } from '../engine/webglGrassEngine';
import {
  getDefaultBlendPartner,
  TEXTURE_TABS,
  TEXTURE_TAB_BY_ID,
  type TextureTabId,
} from '../tabs/registry';
import { downloadBlob } from '../utils/downloadBlob';
import { Material3DPreview } from './Material3DPreview';
import { StudioSlider } from './StudioSlider';

type BlendMaskMode = 'noise' | 'path' | 'radial' | 'gradient' | 'paint';
type BlendDisplayChannel = PbrMapChannel | 'mask';

const MASK_MODES: { id: BlendMaskMode; label: string }[] = [
  { id: 'noise', label: 'Patches' },
  { id: 'path', label: 'Trail' },
  { id: 'radial', label: 'Island' },
  { id: 'gradient', label: 'Gradient' },
  { id: 'paint', label: 'Paint' },
];

const BLEND_VS = `#version 300 es
precision highp float;
precision highp int;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vec2 p = POS[gl_VertexID];
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

const BLEND_FS = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uAlbedoA;
uniform sampler2D uNormalA;
uniform sampler2D uHeightA;
uniform sampler2D uRoughA;
uniform sampler2D uAoA;

uniform sampler2D uAlbedoB;
uniform sampler2D uNormalB;
uniform sampler2D uHeightB;
uniform sampler2D uRoughB;
uniform sampler2D uAoB;

uniform sampler2D uPaintMask;

uniform int uMaskMode;       // 0=noise, 1=path, 2=radial, 3=gradient, 4=paint
uniform int uChannel;        // 0=albedo, 1=normal, 2=height, 3=rough, 4=ao, 5=mask
uniform float uTileGrid;
uniform float uBalance;      // 0..1 (higher = more B)
uniform float uHeightContrast; // 0..1
uniform float uSoftness;     // 0.02..0.85
uniform float uNoiseScale;   // 1..8
uniform float uMaskSeed;
uniform float uHeightBias;   // -0.4..0.4
uniform bool uShowSeams;
uniform float uCanvasRes;

uint pcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
float hash01(uint h) {
  return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}
int wrapI(int x, int p) {
  int r = x % p;
  return r < 0 ? r + p : r;
}
vec2 gradCell(int x, int y, uint seed) {
  uint h = pcgHash(uint(x + 16384) * 374761393u + uint(y + 16384) * 668265263u + seed * 1442695041u);
  float a = hash01(h) * 6.2831853;
  return vec2(cos(a), sin(a));
}
float periodicNoise(vec2 uv, float period, uint seed) {
  float pf = max(1.0, round(period));
  int ip = int(pf);
  vec2 p = uv * pf;
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  int x0 = wrapI(int(i.x), ip);
  int y0 = wrapI(int(i.y), ip);
  int x1 = wrapI(x0 + 1, ip);
  int y1 = wrapI(y0 + 1, ip);
  float n00 = dot(gradCell(x0, y0, seed), f - vec2(0.0, 0.0));
  float n10 = dot(gradCell(x1, y0, seed), f - vec2(1.0, 0.0));
  float n01 = dot(gradCell(x0, y1, seed), f - vec2(0.0, 1.0));
  float n11 = dot(gradCell(x1, y1, seed), f - vec2(1.0, 1.0));
  return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y) * 0.70710678 + 0.5;
}
float periodicFbm(vec2 uv, float period, uint seed) {
  float s = 0.0;
  float a = 0.55;
  float n = 0.0;
  float p = max(1.0, round(period));
  for (int k = 0; k < 4; k++) {
    s += periodicNoise(uv, p, seed + uint(k) * 7919u) * a;
    n += a;
    a *= 0.52;
    p *= 2.0;
  }
  return s / max(0.001, n);
}

float computeRawMask(vec2 macroUv, vec2 tiledUv) {
  uint sd = uint(uMaskSeed * 997.0) + 137u;
  if (uMaskMode == 4) {
    // Interactive painted splat map across viewport
    return texture(uPaintMask, macroUv).r;
  }
  if (uMaskMode == 0) {
    // Seamless organic noise patches
    float n1 = periodicFbm(tiledUv, uNoiseScale, sd);
    float n2 = periodicFbm(tiledUv + vec2(0.37, 0.19), uNoiseScale * 2.0, sd + 503u);
    float f = n1 * 0.76 + n2 * 0.24;
    float edge = 1.0 - uBalance;
    return smoothstep(edge - uSoftness, edge + uSoftness, f);
  }
  if (uMaskMode == 1) {
    // Winding dirt path / trail cutting seamlessly vertically
    float curve = (periodicFbm(vec2(tiledUv.y, 0.25), max(1.0, round(uNoiseScale * 0.5)), sd) - 0.5) * 0.28;
    float edgeNoise = (periodicFbm(tiledUv, uNoiseScale * 2.0, sd + 211u) - 0.5) * 0.14;
    float x = fract(tiledUv.x + curve);
    float dist = abs(x - 0.5) * 2.0 + edgeNoise;
    float width = uBalance * 0.92;
    return 1.0 - smoothstep(width - uSoftness, width + uSoftness, dist);
  }
  if (uMaskMode == 2) {
    // Organic radial island / clearing
    vec2 d = tiledUv - vec2(0.5);
    float rad = length(d) * 1.42;
    float edgeNoise = (periodicFbm(tiledUv, uNoiseScale * 1.5, sd + 331u) - 0.5) * 0.24;
    float radius = uBalance * 0.96;
    return 1.0 - smoothstep(radius - uSoftness, radius + uSoftness, rad + edgeNoise);
  }
  // Mode 3: Gradient wipe with subtle organic edge
  float edgeNoise = (periodicFbm(tiledUv, uNoiseScale * 2.0, sd + 449u) - 0.5) * 0.10;
  float pos = macroUv.x + edgeNoise;
  float split = 1.0 - uBalance;
  return smoothstep(split - uSoftness, split + uSoftness, pos);
}

void main() {
  // Flip Y so canvas top-left corresponds to texture top-left cleanly
  vec2 macroUv = vec2(vUv.x, 1.0 - vUv.y);
  vec2 tiledUv = fract(macroUv * uTileGrid);
  // Sample PBR maps with WebGL standard UV
  vec2 sampleUv = vec2(tiledUv.x, 1.0 - tiledUv.y);

  vec3 colA = texture(uAlbedoA, sampleUv).rgb;
  vec3 nA   = texture(uNormalA, sampleUv).rgb * 2.0 - 1.0;
  float hA  = texture(uHeightA, sampleUv).r;
  float rA  = texture(uRoughA, sampleUv).r;
  float aoA = texture(uAoA, sampleUv).r;

  vec3 colB = texture(uAlbedoB, sampleUv).rgb;
  vec3 nB   = texture(uNormalB, sampleUv).rgb * 2.0 - 1.0;
  float hB  = texture(uHeightB, sampleUv).r;
  float rB  = texture(uRoughB, sampleUv).r;
  float aoB = texture(uAoB, sampleUv).r;

  float rawMask = clamp(computeRawMask(macroUv, tiledUv), 0.0, 1.0);

  // Unreal/Unity-style physical Height-Lerp Blending
  float wB = rawMask;
  if (uHeightContrast > 0.005) {
    float depth = mix(0.65, 0.025, uHeightContrast);
    float ma = (1.0 - rawMask) + hA * (0.6 + 0.6 * uHeightContrast);
    float mb = rawMask + (hB + uHeightBias) * (0.6 + 0.6 * uHeightContrast);
    float maxH = max(ma, mb) - depth;
    float wa = max(ma - maxH, 0.0);
    float wb = max(mb - maxH, 0.0);
    float sum = wa + wb;
    wB = sum > 0.0001 ? (wb / sum) : rawMask;
  }

  // Subtle ambient contact darkening along the material transition seam
  float transitionBand = 4.0 * wB * (1.0 - wB);
  float seamAo = 1.0 - transitionBand * 0.12 * uHeightContrast;

  vec3 outCol = mix(colA, colB, wB) * seamAo;
  vec3 outNorm = normalize(mix(nA, nB, wB));
  float outH = mix(hA, hB, wB);
  float outR = mix(rA, rB, wB);
  float outAo = clamp(mix(aoA, aoB, wB) * seamAo, 0.0, 1.0);

  vec3 rgb;
  if (uChannel == 1) {
    rgb = outNorm * 0.5 + 0.5;
  } else if (uChannel == 2) {
    rgb = vec3(outH);
  } else if (uChannel == 3) {
    rgb = vec3(outR);
  } else if (uChannel == 4) {
    rgb = vec3(outAo);
  } else if (uChannel == 5) {
    rgb = vec3(wB);
  } else {
    rgb = outCol;
  }

  if (uShowSeams && uTileGrid > 1.0) {
    vec2 dist = min(tiledUv, 1.0 - tiledUv);
    float px = min(dist.x, dist.y) * (uCanvasRes / uTileGrid);
    float line = 1.0 - smoothstep(0.0, 1.6, px);
    rgb = mix(rgb, vec3(0.55, 0.85, 0.50), line * 0.65);
  }

  fragColor = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}
`;

interface MaterialBlendPreviewProps {
  activeTabId: TextureTabId;
  activeTabMaps: PbrSnapshotSet | null;
  activeTabTile: boolean;
  sunAngle: number;
  sunElevation: number;
  onExitBlend: () => void;
}

export const MaterialBlendPreview: React.FC<MaterialBlendPreviewProps> = ({
  activeTabId,
  activeTabMaps,
  activeTabTile,
  sunAngle,
  sunElevation,
}) => {
  const { materials, ensureMaterialAvailable } = useMaterialLibrary();

  const [matA, setMatA] = useState<TextureTabId>(activeTabId);
  const [matB, setMatB] = useState<TextureTabId>(() => getDefaultBlendPartner(activeTabId));
  const [maskMode, setMaskMode] = useState<BlendMaskMode>('noise');
  const [displayChannel, setDisplayChannel] = useState<BlendDisplayChannel>('albedo');
  const [tileGrid, setTileGrid] = useState<TileGridSize>(2);
  const [showSeams, setShowSeams] = useState<boolean>(false);
  const [blend3D, setBlend3D] = useState<boolean>(false);
  const [controlsCollapsed, setControlsCollapsed] = useState<boolean>(false);

  // Blend parameters
  const [balance, setBalance] = useState<number>(48);
  const [heightContrast, setHeightContrast] = useState<number>(72);
  const [softness, setSoftness] = useState<number>(22);
  const [noiseScale, setNoiseScale] = useState<number>(2.5);
  const [maskSeed, setMaskSeed] = useState<number>(17);
  const [heightBias, setHeightBias] = useState<number>(0);

  // Interactive paint brush state
  const [paintTarget, setPaintTarget] = useState<'A' | 'B'>('B');
  const [brushSize, setBrushSize] = useState<number>(44);
  const [brushSoftness, setBrushSoftness] = useState<number>(55);
  const [paintVersion, setPaintVersion] = useState<number>(0);

  const [loadingPartner, setLoadingPartner] = useState<boolean>(false);
  const [blended3DMaps, setBlended3DMaps] = useState<PbrSnapshotSet | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const paintCanvasRef = useRef<HTMLCanvasElement | null>(null);
  /** Last brush position in mask pixels while a stroke is active */
  const lastBrushPosRef = useRef<{ x: number; y: number } | null>(null);

  // WebGL resources ref
  const glStateRef = useRef<{
    gl: WebGL2RenderingContext;
    prog: WebGLProgram;
    vao: WebGLVertexArrayObject;
    textures: Record<string, WebGLTexture>;
    loc: (name: string) => WebGLUniformLocation | null;
  } | null>(null);

  // The 3D view ends above the dock, which would otherwise cover its mesh and lighting controls
  const dockRef = useRef<HTMLDivElement | null>(null);
  const [dockHeight, setDockHeight] = useState<number>(150);
  useEffect(() => {
    const dock = dockRef.current;
    if (!dock) return;
    const ro = new ResizeObserver(() => setDockHeight(dock.offsetHeight));
    ro.observe(dock);
    return () => ro.disconnect();
  }, []);

  // Resolve PBR maps for A and B (prefer live activeTabMaps for active tab)
  const mapsA = useMemo(
    () => (matA === activeTabId && activeTabMaps ? activeTabMaps : materials[matA]?.maps ?? null),
    [matA, activeTabId, activeTabMaps, materials]
  );
  const mapsB = useMemo(
    () => (matB === activeTabId && activeTabMaps ? activeTabMaps : materials[matB]?.maps ?? null),
    [matB, activeTabId, activeTabMaps, materials]
  );

  // Auto-bootstrap missing material (e.g. synthesize Dirt if Blend clicked from Grass tab)
  useEffect(() => {
    let cancelled = false;
    const missing: TextureTabId[] = [];
    if (!mapsA) missing.push(matA);
    if (!mapsB && matB !== matA) missing.push(matB);
    if (missing.length === 0) {
      setLoadingPartner(false);
      return;
    }
    setLoadingPartner(true);
    Promise.all(missing.map((id) => ensureMaterialAvailable(id))).finally(() => {
      if (!cancelled) setLoadingPartner(false);
    });
    return () => {
      cancelled = true;
    };
  }, [matA, matB, mapsA, mapsB, ensureMaterialAvailable]);

  // Initialize offscreen 512x512 paint mask canvas
  useEffect(() => {
    if (!paintCanvasRef.current) {
      const c = document.createElement('canvas');
      c.width = 512;
      c.height = 512;
      const ctx = c.getContext('2d')!;
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, 512, 512);
      // Seed a natural diagonal soft dab so Paint mode immediately shows an example blend
      const grad = ctx.createRadialGradient(256, 256, 20, 256, 256, 175);
      grad.addColorStop(0, 'rgba(255,255,255,1)');
      grad.addColorStop(1, 'rgba(255,255,255,0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 512, 512);
      paintCanvasRef.current = c;
      setPaintVersion((v) => v + 1);
    }
  }, []);

  // Initialize WebGL2 Blend program
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      preserveDrawingBuffer: true,
    });
    if (!gl) return;

    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type)!;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    };
    const vs = compile(gl.VERTEX_SHADER, BLEND_VS);
    const fs = compile(gl.FRAGMENT_SHADER, BLEND_FS);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    const vao = gl.createVertexArray()!;
    const names = [
      'albedoA', 'normalA', 'heightA', 'roughA', 'aoA',
      'albedoB', 'normalB', 'heightB', 'roughB', 'aoB',
      'paintMask',
    ];
    const textures: Record<string, WebGLTexture> = {};
    for (const name of names) {
      const t = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      const wrap = name === 'paintMask' ? gl.CLAMP_TO_EDGE : gl.REPEAT;
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
      gl.texImage2D(
        gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
        new Uint8Array([128, 128, 128, 255])
      );
      textures[name] = t;
    }
    gl.bindTexture(gl.TEXTURE_2D, null);

    const locations = new Map<string, WebGLUniformLocation | null>();
    const loc = (name: string) => {
      let l = locations.get(name);
      if (l === undefined) {
        l = gl.getUniformLocation(prog, name);
        locations.set(name, l);
      }
      return l;
    };

    glStateRef.current = { gl, prog, vao, textures, loc };
    return () => {
      for (const t of Object.values(textures)) gl.deleteTexture(t);
      gl.deleteProgram(prog);
      gl.deleteVertexArray(vao);
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      glStateRef.current = null;
    };
  }, []);

  // Upload PBR textures whenever mapsA / mapsB change
  const uploadMapSet = useCallback((prefix: 'A' | 'B', maps: PbrSnapshotSet | null) => {
    const st = glStateRef.current;
    if (!st || !maps) return;
    const { gl, textures } = st;
    const entries: Array<[string, HTMLCanvasElement]> = [
      [`albedo${prefix}`, maps.albedo],
      [`normal${prefix}`, maps.normal],
      [`height${prefix}`, maps.height],
      [`rough${prefix}`, maps.roughness],
      [`ao${prefix}`, maps.ao],
    ];
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 1);
    for (const [key, src] of entries) {
      if (src.width === 0 || src.height === 0) continue;
      gl.bindTexture(gl.TEXTURE_2D, textures[key]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    }
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }, []);

  useEffect(() => {
    uploadMapSet('A', mapsA);
  }, [mapsA, uploadMapSet]);

  useEffect(() => {
    uploadMapSet('B', mapsB);
  }, [mapsB, uploadMapSet]);

  // Upload paint mask whenever painted
  useEffect(() => {
    const st = glStateRef.current;
    const pc = paintCanvasRef.current;
    if (!st || !pc) return;
    const { gl, textures } = st;
    gl.bindTexture(gl.TEXTURE_2D, textures.paintMask);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, pc);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }, [paintVersion]);

  const drawBlendChannel = useCallback(
    (channelIdx: number, gridOverride?: number, seamsOverride?: boolean) => {
      const st = glStateRef.current;
      const canvas = canvasRef.current;
      if (!st || !canvas || !mapsA || !mapsB) return;
      const { gl, prog, vao, textures, loc } = st;

      const size = 1024;
      if (canvas.width !== size || canvas.height !== size) {
        canvas.width = size;
        canvas.height = size;
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, size, size);
      gl.useProgram(prog);
      gl.bindVertexArray(vao);

      const bindings: Array<[number, string, string]> = [
        [0, 'uAlbedoA', 'albedoA'],
        [1, 'uNormalA', 'normalA'],
        [2, 'uHeightA', 'heightA'],
        [3, 'uRoughA', 'roughA'],
        [4, 'uAoA', 'aoA'],
        [5, 'uAlbedoB', 'albedoB'],
        [6, 'uNormalB', 'normalB'],
        [7, 'uHeightB', 'heightB'],
        [8, 'uRoughB', 'roughB'],
        [9, 'uAoB', 'aoB'],
        [10, 'uPaintMask', 'paintMask'],
      ];
      for (const [unit, uName, texKey] of bindings) {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, textures[texKey]);
        gl.uniform1i(loc(uName), unit);
      }

      const modeIdx = MASK_MODES.findIndex((m) => m.id === maskMode);
      gl.uniform1i(loc('uMaskMode'), Math.max(0, modeIdx));
      gl.uniform1i(loc('uChannel'), channelIdx);
      gl.uniform1f(loc('uTileGrid'), gridOverride ?? tileGrid);
      gl.uniform1f(loc('uBalance'), balance / 100);
      gl.uniform1f(loc('uHeightContrast'), heightContrast / 100);
      gl.uniform1f(loc('uSoftness'), 0.02 + (softness / 100) * 0.55);
      gl.uniform1f(loc('uNoiseScale'), noiseScale);
      gl.uniform1f(loc('uMaskSeed'), maskSeed);
      gl.uniform1f(loc('uHeightBias'), heightBias / 100);
      gl.uniform1i(
        loc('uShowSeams'),
        (seamsOverride ?? showSeams) ? 1 : 0
      );
      gl.uniform1f(loc('uCanvasRes'), size);

      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    [
      mapsA,
      mapsB,
      maskMode,
      tileGrid,
      balance,
      heightContrast,
      softness,
      noiseScale,
      maskSeed,
      heightBias,
      showSeams,
    ]
  );

  // Redraw 2D canvas whenever parameters or maps change
  useEffect(() => {
    if (!mapsA || !mapsB) return;
    const chIdx =
      displayChannel === 'normal'
        ? 1
        : displayChannel === 'height'
          ? 2
          : displayChannel === 'roughness'
            ? 3
            : displayChannel === 'ao'
              ? 4
              : displayChannel === 'mask'
                ? 5
                : 0;
    drawBlendChannel(chIdx);
  }, [drawBlendChannel, displayChannel, mapsA, mapsB, paintVersion]);

  // Bake blended 5-map PBR set when 3D Blend preview is enabled
  useEffect(() => {
    if (!blend3D || !mapsA || !mapsB || !canvasRef.current) return;
    const snapSize = 512;
    const channels: Array<[PbrMapChannel, number]> = [
      ['albedo', 0],
      ['normal', 1],
      ['height', 2],
      ['roughness', 3],
      ['ao', 4],
    ];
    const out = {} as PbrSnapshotSet;
    for (const [ch, idx] of channels) {
      drawBlendChannel(idx, 1, false);
      const copy = document.createElement('canvas');
      copy.width = snapSize;
      copy.height = snapSize;
      const ctx = copy.getContext('2d')!;
      ctx.drawImage(canvasRef.current, 0, 0, snapSize, snapSize);
      out[ch] = copy;
    }
    // Restore 2D preview canvas
    const curIdx =
      displayChannel === 'normal'
        ? 1
        : displayChannel === 'height'
          ? 2
          : displayChannel === 'roughness'
            ? 3
            : displayChannel === 'ao'
              ? 4
              : displayChannel === 'mask'
                ? 5
                : 0;
    drawBlendChannel(curIdx);
    setBlended3DMaps(out);
  }, [blend3D, mapsA, mapsB, drawBlendChannel, displayChannel, paintVersion]);

  // Paint brush pointer handlers (active in 'paint' mode on 2D canvas)
  const applyBrushAtClientPos = useCallback(
    (clientX: number, clientY: number) => {
      const canvas = canvasRef.current;
      const pc = paintCanvasRef.current;
      if (!canvas || !pc) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const nx = (clientX - rect.left) / rect.width;
      const ny = (clientY - rect.top) / rect.height;
      const cx = nx * pc.width;
      const cy = ny * pc.height;
      const r = (brushSize / 100) * 90 + 10;
      const innerR = r * Math.max(0.05, 1 - brushSoftness / 100);

      const ctx = pc.getContext('2d')!;
      const col = paintTarget === 'B' ? '255,255,255' : '0,0,0';
      // Fast strokes only report a few positions: fill the gaps so they stay continuous
      const from = lastBrushPosRef.current ?? { x: cx, y: cy };
      const dabs = Math.max(1, Math.ceil(Math.hypot(cx - from.x, cy - from.y) / (r * 0.35)));
      for (let i = 1; i <= dabs; i++) {
        const x = from.x + ((cx - from.x) * i) / dabs;
        const y = from.y + ((cy - from.y) * i) / dabs;
        const grad = ctx.createRadialGradient(x, y, innerR, x, y, r);
        grad.addColorStop(0, `rgba(${col},0.92)`);
        grad.addColorStop(1, `rgba(${col},0)`);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
      }
      lastBrushPosRef.current = { x: cx, y: cy };

      setPaintVersion((v) => v + 1);
    },
    [brushSize, brushSoftness, paintTarget]
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (maskMode !== 'paint' || blend3D) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    lastBrushPosRef.current = null;
    applyBrushAtClientPos(e.clientX, e.clientY);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!lastBrushPosRef.current || maskMode !== 'paint' || blend3D) return;
    applyBrushAtClientPos(e.clientX, e.clientY);
  };

  const handlePointerUp = () => {
    lastBrushPosRef.current = null;
  };

  const handleClearPaint = (fillB: boolean) => {
    const pc = paintCanvasRef.current;
    if (!pc) return;
    const ctx = pc.getContext('2d')!;
    ctx.fillStyle = fillB ? '#ffffff' : '#000000';
    ctx.fillRect(0, 0, pc.width, pc.height);
    setPaintVersion((v) => v + 1);
  };

  const handleSwapMaterials = () => {
    setMatA(matB);
    setMatB(matA);
  };

  const handleExportBlendedPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (!blob) return;
      downloadBlob(blob, `blend-${matA}-${matB}-${displayChannel}.png`);
    }, 'image/png');
  };

  const defA = TEXTURE_TAB_BY_ID[matA];
  const defB = TEXTURE_TAB_BY_ID[matB];

  return (
    <div
      data-no-pan="true"
      className="absolute inset-0 z-10 flex items-center justify-center overflow-hidden bg-[#070a09] select-none"
    >
      {/* 2D WebGL2 Height-Blend Canvas (always mounted to bake 3D maps seamlessly) */}
      <div
        className={[
          'relative flex h-full w-full items-center justify-center p-4 pb-32 pt-14 sm:p-8 sm:pb-36 sm:pt-16',
          blend3D ? 'hidden' : 'flex',
        ].join(' ')}
      >
        <div className="relative aspect-square max-h-full max-w-full overflow-hidden rounded-lg border border-[#223028] shadow-[0_18px_50px_rgba(0,0,0,0.72)]">
          <canvas
            ref={canvasRef}
            width={1024}
            height={1024}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            className={[
              'block h-full w-full object-contain',
              maskMode === 'paint' ? 'cursor-crosshair touch-none' : 'cursor-default',
            ].join(' ')}
          />
          {loadingPartner && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-[#090c0b]/78 backdrop-blur-xs">
              <RefreshCw className="h-5 w-5 animate-spin text-[#82d474]" />
              <span className="text-xs font-medium text-[#d2e0d6]">
                Synthesizing {defB.label} PBR maps…
              </span>
            </div>
          )}
          {maskMode === 'paint' && !loadingPartner && (
            <div className="pointer-events-none absolute top-2.5 left-2.5 rounded-md border border-[#2b3c32] bg-[#0c120f]/85 px-2 py-1 text-[10.5px] font-medium text-[#c5d7ca] backdrop-blur-sm">
              Drag on surface to paint{' '}
              <span style={{ color: paintTarget === 'A' ? defA.accentHex : defB.accentHex }}>
                {paintTarget === 'A' ? defA.label : defB.label}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* 3D Interactive PBR Preview of the Height-Blended Surface */}
      {blend3D && (
        <div className="absolute inset-x-0 top-0" style={{ bottom: dockHeight + 12 }}>
          <Material3DPreview
            maps={blended3DMaps}
            tile={activeTabTile}
            pixelated={false}
            sunAngle={sunAngle}
            sunElevation={sunElevation}
          />
        </div>
      )}

      {/* Floating Bottom Multi-Material Blend Studio Dock */}
      <div
        ref={dockRef}
        className="pointer-events-auto absolute bottom-3 left-1/2 z-30 w-[min(780px,calc(100%-16px))] -translate-x-1/2 rounded-xl border border-[#25352c] bg-[#0d1210]/94 shadow-[0_14px_38px_rgba(0,0,0,0.72)] backdrop-blur-md"
      >
        {/* Top Row: Material A <-> Material B, Mask Mode, 2D/3D, Tile Grid, Export, Collapse */}
        <div className="flex flex-wrap items-center justify-between gap-1.5 px-2.5 py-2">
          {/* Material Pair Selector */}
          <div className="flex items-center gap-1">
            <span className="hidden items-center gap-1 text-[10.5px] font-semibold text-[#7f9387] sm:inline-flex">
              <Layers className="h-3.5 w-3.5 text-[#82d474]" />
            </span>
            <select
              aria-label="Material A"
              value={matA}
              onChange={(e) => setMatA(e.target.value as TextureTabId)}
              className="h-7 cursor-pointer rounded-md border border-[#26362d] bg-[#131a17] px-2 text-[11px] font-semibold text-[#e3ebe5] outline-none hover:border-[#395043]"
              style={{ color: defA.accentHex }}
            >
              {TEXTURE_TABS.map((t) => (
                <option key={t.id} value={t.id} className="bg-[#0d1110] text-[#e3ebe5]">
                  A: {t.label}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={handleSwapMaterials}
              title="Swap Material A and Material B"
              className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-md border border-[#223028] bg-[#131a17] text-[#9cb0a3] transition hover:border-[#374d40] hover:text-[#e3ebe5]"
            >
              <ArrowLeftRight className="h-3.5 w-3.5" />
            </button>

            <select
              aria-label="Material B"
              value={matB}
              onChange={(e) => setMatB(e.target.value as TextureTabId)}
              className="h-7 cursor-pointer rounded-md border border-[#26362d] bg-[#131a17] px-2 text-[11px] font-semibold text-[#e3ebe5] outline-none hover:border-[#395043]"
              style={{ color: defB.accentHex }}
            >
              {TEXTURE_TABS.map((t) => (
                <option key={t.id} value={t.id} className="bg-[#0d1110] text-[#e3ebe5]">
                  B: {t.label}
                </option>
              ))}
            </select>
          </div>

          {/* Mask Mode Pills */}
          <div className="inline-flex items-center gap-0.5 rounded-[7px] border border-[#1f2b24] bg-[#090d0b] p-0.5">
            {MASK_MODES.map((m) => {
              const active = maskMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setMaskMode(m.id)}
                  className={[
                    'cursor-pointer whitespace-nowrap rounded-[5px] px-2 py-1 text-[10.5px] font-medium transition',
                    active
                      ? 'bg-[#66b858]/22 text-[#8fe082]'
                      : 'text-[#8a9b90] hover:text-[#e3ebe5]',
                  ].join(' ')}
                >
                  {m.label}
                </button>
              );
            })}
          </div>

          {/* Right Action Controls: 3D Blend, Tile Grid, Export, Toggle Sliders */}
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setBlend3D((v) => !v)}
              title="Inspect blended Grass + Dirt surface in interactive 3D"
              className={[
                'inline-flex h-7 cursor-pointer items-center gap-1 rounded-md border px-2 text-[11px] font-semibold transition',
                blend3D
                  ? 'border-[#82d474] bg-[#66b858] text-[#081207]'
                  : 'border-[#223028] bg-[#131a17] text-[#a8c5b1] hover:border-[#374d40] hover:text-[#e3ebe5]',
              ].join(' ')}
            >
              <Box className="h-3 w-3" />
              <span>3D</span>
            </button>

            {!blend3D && (
              <>
                <button
                  type="button"
                  onClick={() =>
                    setTileGrid((g) => (g === 4 ? 1 : ((g + 1) as TileGridSize)))
                  }
                  title="Cycle tiled grid preview (1×1–4×4)"
                  className="inline-flex h-7 cursor-pointer items-center gap-1 rounded-md border border-[#223028] bg-[#131a17] px-2 font-mono text-[10.5px] font-medium text-[#a8c5b1] transition hover:border-[#374d40] hover:text-[#e3ebe5]"
                >
                  {tileGrid <= 2 ? (
                    <Grid2x2 className="h-3 w-3" />
                  ) : (
                    <Grid3x3 className="h-3 w-3" />
                  )}
                  <span>{tileGrid}×</span>
                </button>

                <button
                  type="button"
                  onClick={() => setShowSeams((v) => !v)}
                  title="Toggle tile seam overlay"
                  className={[
                    'hidden h-7 cursor-pointer items-center rounded-md border px-2 text-[10.5px] font-medium transition sm:inline-flex',
                    showSeams
                      ? 'border-[#66b858]/50 bg-[#66b858]/16 text-[#82d474]'
                      : 'border-[#223028] bg-[#131a17] text-[#8a9b90] hover:text-[#e3ebe5]',
                  ].join(' ')}
                >
                  Seams
                </button>
              </>
            )}

            <button
              type="button"
              onClick={handleExportBlendedPng}
              title="Download blended preview PNG"
              className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-md border border-[#223028] bg-[#131a17] text-[#9cb0a3] transition hover:border-[#374d40] hover:text-[#e3ebe5]"
            >
              <Download className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              onClick={() => setControlsCollapsed((v) => !v)}
              title={controlsCollapsed ? 'Expand blend controls' : 'Collapse blend controls'}
              className={[
                'inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-md border transition',
                !controlsCollapsed
                  ? 'border-[#66b858]/45 bg-[#66b858]/14 text-[#82d474]'
                  : 'border-[#223028] bg-[#131a17] text-[#9cb0a3] hover:text-[#e3ebe5]',
              ].join(' ')}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Collapsible Blend Sliders & Channel Inspector */}
        {!controlsCollapsed && (
          <div className="border-t border-[#1e2a23] px-3 py-2.5">
            {!blend3D && (
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex items-center gap-0.5 rounded-[6px] border border-[#1f2b24] bg-[#090d0b] p-0.5">
                  {PBR_MAP_CHANNELS.map((ch) => {
                    const active = displayChannel === ch.id;
                    return (
                      <button
                        key={ch.id}
                        type="button"
                        onClick={() => setDisplayChannel(ch.id)}
                        className={[
                          'cursor-pointer rounded-[4px] px-2 py-0.5 text-[10.5px] font-medium transition',
                          active
                            ? 'bg-[#66b858]/22 text-[#8fe082]'
                            : 'text-[#8a9b90] hover:text-[#e3ebe5]',
                        ].join(' ')}
                      >
                        {ch.shortLabel}
                      </button>
                    );
                  })}
                  <button
                    type="button"
                    onClick={() => setDisplayChannel('mask')}
                    className={[
                      'cursor-pointer rounded-[4px] px-2 py-0.5 text-[10.5px] font-medium transition',
                      displayChannel === 'mask'
                        ? 'bg-[#66b858]/22 text-[#8fe082]'
                        : 'text-[#8a9b90] hover:text-[#e3ebe5]',
                    ].join(' ')}
                  >
                    Mask
                  </button>
                </div>

                {maskMode === 'paint' ? (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => setPaintTarget('A')}
                      className={[
                        'inline-flex cursor-pointer items-center gap-1 rounded-md border px-2 py-0.5 text-[10.5px] font-medium transition',
                        paintTarget === 'A'
                          ? 'border-[#66b858]/55 bg-[#66b858]/16 text-[#e3ebe5]'
                          : 'border-[#223028] bg-[#131a17] text-[#8a9b90]',
                      ].join(' ')}
                    >
                      <Paintbrush className="h-3 w-3" style={{ color: defA.accentHex }} />
                      <span>Paint {defA.label}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setPaintTarget('B')}
                      className={[
                        'inline-flex cursor-pointer items-center gap-1 rounded-md border px-2 py-0.5 text-[10.5px] font-medium transition',
                        paintTarget === 'B'
                          ? 'border-[#66b858]/55 bg-[#66b858]/16 text-[#e3ebe5]'
                          : 'border-[#223028] bg-[#131a17] text-[#8a9b90]',
                      ].join(' ')}
                    >
                      <Paintbrush className="h-3 w-3" style={{ color: defB.accentHex }} />
                      <span>Paint {defB.label}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleClearPaint(false)}
                      title={`Fill canvas with ${defA.label}`}
                      className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[#223028] bg-[#131a17] px-2 py-0.5 text-[10.5px] text-[#9cb0a3] hover:text-[#e3ebe5]"
                    >
                      <Eraser className="h-3 w-3" />
                      <span>Clear</span>
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => setMaskSeed((s) => (s + 13) % 997)}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[#223028] bg-[#131a17] px-2 py-0.5 text-[10.5px] font-medium text-[#9cb0a3] transition hover:border-[#374d40] hover:text-[#e3ebe5]"
                  >
                    <RotateCcw className="h-3 w-3" />
                    <span>Shuffle Mask</span>
                  </button>
                )}
              </div>
            )}

            {/* Compact Responsive Slider Grid */}
            <div className="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-4">
              {maskMode === 'paint' ? (
                <>
                  <div>
                    <div className="mb-0.5 flex items-center justify-between text-[10.5px]">
                      <span className="text-[#8a9b90]">Brush Size</span>
                      <span className="font-mono text-[#82d474]">{brushSize}%</span>
                    </div>
                    <StudioSlider
                      min={5}
                      max={100}
                      step={1}
                      value={brushSize}
                      ariaLabel="Brush Size"
                      onChange={setBrushSize}
                    />
                  </div>
                  <div>
                    <div className="mb-0.5 flex items-center justify-between text-[10.5px]">
                      <span className="text-[#8a9b90]">Brush Softness</span>
                      <span className="font-mono text-[#82d474]">{brushSoftness}%</span>
                    </div>
                    <StudioSlider
                      min={0}
                      max={100}
                      step={1}
                      value={brushSoftness}
                      ariaLabel="Brush Softness"
                      onChange={setBrushSoftness}
                    />
                  </div>
                </>
              ) : (
                <>
                  <div>
                    <div className="mb-0.5 flex items-center justify-between text-[10.5px]">
                      <span className="text-[#8a9b90]">Blend Balance</span>
                      <span className="font-mono text-[#82d474]">{balance}%</span>
                    </div>
                    <StudioSlider
                      min={0}
                      max={100}
                      step={1}
                      value={balance}
                      ariaLabel="Blend Balance"
                      onChange={setBalance}
                    />
                  </div>
                  <div>
                    <div className="mb-0.5 flex items-center justify-between text-[10.5px]">
                      <span className="text-[#8a9b90]">Edge Softness</span>
                      <span className="font-mono text-[#82d474]">{softness}%</span>
                    </div>
                    <StudioSlider
                      min={0}
                      max={100}
                      step={1}
                      value={softness}
                      ariaLabel="Edge Softness"
                      onChange={setSoftness}
                    />
                  </div>
                </>
              )}

              <div>
                <div className="mb-0.5 flex items-center justify-between text-[10.5px]">
                  <span className="text-[#8a9b90]">Height Contrast</span>
                  <span className="font-mono text-[#82d474]">{heightContrast}%</span>
                </div>
                <StudioSlider
                  min={0}
                  max={100}
                  step={1}
                  value={heightContrast}
                  ariaLabel="Height Contrast"
                  onChange={setHeightContrast}
                />
              </div>

              {maskMode === 'paint' ? (
                <div>
                  <div className="mb-0.5 flex items-center justify-between text-[10.5px]">
                    <span className="text-[#8a9b90]">Height Offset</span>
                    <span className="font-mono text-[#82d474]">
                      {heightBias > 0 ? `+${heightBias}` : heightBias}
                    </span>
                  </div>
                  <StudioSlider
                    min={-40}
                    max={40}
                    step={1}
                    value={heightBias}
                    ariaLabel="Height Offset"
                    onChange={setHeightBias}
                  />
                </div>
              ) : (
                <div>
                  <div className="mb-0.5 flex items-center justify-between text-[10.5px]">
                    <span className="text-[#8a9b90]">Mask Scale</span>
                    <span className="font-mono text-[#82d474]">{noiseScale.toFixed(1)}×</span>
                  </div>
                  <StudioSlider
                    min={1}
                    max={8}
                    step={0.5}
                    value={noiseScale}
                    ariaLabel="Mask Scale"
                    onChange={setNoiseScale}
                  />
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
