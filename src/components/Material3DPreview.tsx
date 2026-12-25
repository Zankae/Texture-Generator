import React, { useEffect, useRef, useState } from 'react';
import { Globe, Layers, Mountain, RotateCcw, Square, Sun } from 'lucide-react';
import type { PbrSnapshotSet } from '../engine/webglGrassEngine';

export type PreviewMeshType = 'terrain' | 'sphere' | 'plane';

interface Material3DPreviewProps {
  maps: PbrSnapshotSet | null;
  tile: boolean;
  pixelated: boolean;
  pixelGridRes?: number;
  sunAngle: number;
  sunElevation: number;
}

const PBR_3D_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aTangent;
layout(location = 3) in vec2 aUv;

uniform mat4 uViewProj;
uniform sampler2D uHeightMap;
uniform float uRepeat;
uniform float uDispScale;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vTangent;
out vec2 vUv;

void main() {
  vec2 uv = aUv * uRepeat;
  float h = textureLod(uHeightMap, uv, 0.0).r;
  vec3 displaced = aPos + aNormal * ((h - 0.5) * uDispScale);

  vWorldPos = displaced;
  vNormal = normalize(aNormal);
  vTangent = normalize(aTangent);
  vUv = uv;

  gl_Position = uViewProj * vec4(displaced, 1.0);
}
`;

const PBR_3D_FS = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vTangent;
in vec2 vUv;

uniform sampler2D uAlbedoMap;
uniform sampler2D uNormalMap;
uniform sampler2D uHeightMap;
uniform sampler2D uRoughnessMap;
uniform sampler2D uAoMap;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform float uNormalStrength;
uniform float uPomDepth;
uniform float uVoxelGrid;

out vec4 fragColor;

const float PI = 3.14159265359;

float distGGX(vec3 N, vec3 H, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float NdotH = max(dot(N, H), 0.0);
  float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 0.0001);
}

float geomSchlickGGX(float NdotV, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) * 0.125;
  return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float geomSmith(vec3 N, vec3 V, vec3 L, float roughness) {
  float NdotV = max(dot(N, V), 0.0);
  float NdotL = max(dot(N, L), 0.0);
  return geomSchlickGGX(NdotV, roughness) * geomSchlickGGX(NdotL, roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 acesToneMap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Interleaved Gradient Noise to break up any residual smooth-POM layer banding
float interleavedGradientNoise(vec2 fragCoord) {
  return fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
}

float sampleVoxelHeight(vec2 cell, float grid) {
  return textureLod(uHeightMap, (cell + 0.5) / grid, 0.0).r;
}

struct VoxelHit {
  vec2 cell;
  vec2 hitPosGrid;
  float hitHeight;
  float cellHeight;
  vec3 normalTS;
  bool isWall;
};

// Exact 2D Amanatides-Woo DDA raymarch for Pixel Art / Voxel heightfields:
// Zero layer slicing, zero zebra striping, razor-sharp crisp cube walls at every angle!
VoxelHit traceVoxelPom(vec2 uv, vec3 viewTS, float depthScale, float grid) {
  float absVz = max(abs(viewTS.z), 0.22);
  vec2 maxShift = (viewTS.xy / absVz) * depthScale;
  vec2 p = uv * grid;
  vec2 rayDelta = -maxShift * grid;

  vec2 cell = floor(p);
  float currH = sampleVoxelHeight(cell, grid);

  VoxelHit res;
  res.cell = cell;
  res.hitPosGrid = p;
  res.hitHeight = currH;
  res.cellHeight = currH;
  res.normalTS = vec3(0.0, 0.0, 1.0);
  res.isWall = false;

  if (currH >= 0.998) {
    res.hitHeight = 1.0;
    return res;
  }

  vec2 absDelta = abs(rayDelta);
  vec2 stepDir = vec2(
    rayDelta.x > 1e-6 ? 1.0 : (rayDelta.x < -1e-6 ? -1.0 : 0.0),
    rayDelta.y > 1e-6 ? 1.0 : (rayDelta.y < -1e-6 ? -1.0 : 0.0)
  );
  vec2 tDelta = vec2(
    absDelta.x > 1e-6 ? (1.0 / absDelta.x) : 1e6,
    absDelta.y > 1e-6 ? (1.0 / absDelta.y) : 1e6
  );
  vec2 tMax = vec2(
    stepDir.x > 0.0 ? ((cell.x + 1.0 - p.x) * tDelta.x) : (stepDir.x < 0.0 ? ((p.x - cell.x) * tDelta.x) : 1e6),
    stepDir.y > 0.0 ? ((cell.y + 1.0 - p.y) * tDelta.y) : (stepDir.y < 0.0 ? ((p.y - cell.y) * tDelta.y) : 1e6)
  );

  float tCurr = 0.0;

  for (int i = 0; i < 512; i++) {
    bool stepX = tMax.x < tMax.y;
    float tNext = stepX ? tMax.x : tMax.y;
    float tClamped = min(tNext, 1.0);

    // Did ray hit the TOP face of the current voxel column before exiting?
    if (1.0 - tClamped <= currH) {
      float tHit = clamp(1.0 - currH, tCurr, tClamped);
      res.cell = cell;
      res.hitPosGrid = p + rayDelta * tHit;
      res.hitHeight = currH;
      res.cellHeight = currH;
      res.normalTS = vec3(0.0, 0.0, 1.0);
      res.isWall = false;
      return res;
    }

    if (tNext >= 1.0) {
      res.cell = cell;
      res.hitPosGrid = p + rayDelta;
      res.hitHeight = currH;
      res.cellHeight = currH;
      res.normalTS = vec3(0.0, 0.0, 1.0);
      res.isWall = false;
      return res;
    }

    // Cross into adjacent voxel column
    if (stepX) {
      cell.x += stepDir.x;
      tMax.x += tDelta.x;
    } else {
      cell.y += stepDir.y;
      tMax.y += tDelta.y;
    }
    tCurr = tNext;
    currH = sampleVoxelHeight(cell, grid);

    // Did ray strike the VERTICAL SIDE WALL of the entered voxel column?
    float rayH = 1.0 - tCurr;
    if (rayH <= currH) {
      res.cell = cell;
      res.hitPosGrid = p + rayDelta * tCurr;
      res.hitHeight = rayH;
      res.cellHeight = currH;
      res.normalTS = stepX ? vec3(-stepDir.x, 0.0, 0.0) : vec3(0.0, -stepDir.y, 0.0);
      res.isWall = true;
      return res;
    }
  }

  res.cell = cell;
  res.hitPosGrid = p + rayDelta * tCurr;
  res.hitHeight = currH;
  res.cellHeight = currH;
  res.normalTS = vec3(0.0, 0.0, 1.0);
  res.isWall = false;
  return res;
}

// Exact 2D DDA self-shadow ray for Voxel POM (starts nudged outside hit face — zero self-acne!)
float traceVoxelShadow(VoxelHit hit, vec3 lightTS, float depthScale, float grid) {
  if (lightTS.z <= 0.04 || hit.hitHeight >= 0.99) return 1.0;
  if (hit.isWall && dot(hit.normalTS, lightTS) <= 0.0) return 0.35;

  float remaining = 1.0 - hit.hitHeight;
  vec2 startP = hit.hitPosGrid + hit.normalTS.xy * 0.006;
  float startH = hit.hitHeight + 0.008;
  vec2 rayDelta = (lightTS.xy / max(lightTS.z, 0.25)) * depthScale * remaining * grid;

  vec2 absDelta = abs(rayDelta);
  vec2 stepDir = vec2(
    rayDelta.x > 1e-6 ? 1.0 : (rayDelta.x < -1e-6 ? -1.0 : 0.0),
    rayDelta.y > 1e-6 ? 1.0 : (rayDelta.y < -1e-6 ? -1.0 : 0.0)
  );
  vec2 tDelta = vec2(
    absDelta.x > 1e-6 ? (1.0 / absDelta.x) : 1e6,
    absDelta.y > 1e-6 ? (1.0 / absDelta.y) : 1e6
  );

  vec2 cell = floor(startP);
  vec2 tMax = vec2(
    stepDir.x > 0.0 ? ((cell.x + 1.0 - startP.x) * tDelta.x) : (stepDir.x < 0.0 ? ((startP.x - cell.x) * tDelta.x) : 1e6),
    stepDir.y > 0.0 ? ((cell.y + 1.0 - startP.y) * tDelta.y) : (stepDir.y < 0.0 ? ((startP.y - cell.y) * tDelta.y) : 1e6)
  );

  for (int i = 0; i < 96; i++) {
    bool stepX = tMax.x < tMax.y;
    float tNext = stepX ? tMax.x : tMax.y;
    if (tNext >= 1.0) break;

    if (stepX) {
      cell.x += stepDir.x;
      tMax.x += tDelta.x;
    } else {
      cell.y += stepDir.y;
      tMax.y += tDelta.y;
    }

    float rayH = startH + tNext * remaining;
    float colH = sampleVoxelHeight(cell, grid);
    if (colH > rayH + 0.004) {
      // Soft slight fade with shadow distance so close overhangs cast rich shadows
      return mix(0.28, 0.55, clamp(tNext * 1.4, 0.0, 1.0));
    }
  }

  return 1.0;
}

// Smooth Parallax Occlusion Mapping (64 adaptive layers + IGN jitter + 5-step binary search)
// Returns vec3(displacedUv.x, displacedUv.y, hitHeight)
vec3 parallaxOcclusionMapSmooth(vec2 uv, vec3 viewTS, vec2 ddx, vec2 ddy, float depthScale) {
  float absVz = abs(viewTS.z);
  float numLayers = floor(mix(64.0, 20.0, clamp(absVz, 0.0, 1.0)));
  float layerDepth = 1.0 / numLayers;

  vec2 maxShift = (viewTS.xy / max(absVz, 0.24)) * depthScale;
  vec2 deltaUv = maxShift / numLayers;

  // Sub-layer IGN jitter breaks up coherent horizontal layer slicing on steep blade edges
  float jitter = interleavedGradientNoise(gl_FragCoord.xy);
  vec2 curUv = uv - deltaUv * jitter;
  float curLayerDepth = layerDepth * jitter;
  float curHeight = textureGrad(uHeightMap, curUv, ddx, ddy).r;
  float curMapDepth = 1.0 - curHeight;

  vec2 prevUv = uv;
  float prevLayerDepth = 0.0;

  for (int i = 0; i < 64; i++) {
    if (curLayerDepth >= curMapDepth || float(i) >= numLayers) break;
    prevUv = curUv;
    prevLayerDepth = curLayerDepth;
    curUv -= deltaUv;
    curLayerDepth += layerDepth;
    curHeight = textureGrad(uHeightMap, curUv, ddx, ddy).r;
    curMapDepth = 1.0 - curHeight;
  }

  // 5 binary-search refinement steps for smooth, artifact-free intersection
  vec2 loUv = prevUv;
  vec2 hiUv = curUv;
  float loDepth = prevLayerDepth;
  float hiDepth = curLayerDepth;

  for (int j = 0; j < 5; j++) {
    vec2 midUv = 0.5 * (loUv + hiUv);
    float midDepth = 0.5 * (loDepth + hiDepth);
    float midMapDepth = 1.0 - textureGrad(uHeightMap, midUv, ddx, ddy).r;
    if (midDepth < midMapDepth) {
      loUv = midUv;
      loDepth = midDepth;
    } else {
      hiUv = midUv;
      hiDepth = midDepth;
    }
  }

  vec2 finalUv = 0.5 * (loUv + hiUv);
  float sampledH = textureGrad(uHeightMap, finalUv, ddx, ddy).r;
  float finalHeight = max(clamp(1.0 - 0.5 * (loDepth + hiDepth), 0.0, 1.0), sampledH);
  return vec3(finalUv, finalHeight);
}

// Smooth tangent-space POM micro self-shadowing with slope bias + jitter (zero zebra acne!)
float computeSmoothPomSelfShadow(vec2 uv, float hitHeight, vec3 lightTS, vec2 ddx, vec2 ddy, float depthScale) {
  if (lightTS.z <= 0.05 || hitHeight >= 0.985) return 1.0;

  const int STEPS = 14;
  float remaining = 1.0 - hitHeight;
  vec2 rayDirUv = (lightTS.xy / max(lightTS.z, 0.28)) * depthScale * remaining;
  vec2 stepUv = rayDirUv / float(STEPS);
  float stepH = remaining / float(STEPS);

  float jitter = interleavedGradientNoise(gl_FragCoord.xy + 17.3);
  float occ = 0.0;
  vec2 curUv = uv + stepUv * (0.5 + 0.5 * jitter);
  float curH = hitHeight + 0.022 + stepH * (0.5 + 0.5 * jitter);

  for (int i = 1; i <= STEPS; i++) {
    float h = textureGrad(uHeightMap, curUv, ddx, ddy).r;
    float diff = h - curH;
    if (diff > 0.0) {
      float falloff = 1.0 - (float(i) / float(STEPS)) * 0.45;
      occ = max(occ, diff * falloff * 3.4);
    }
    curUv += stepUv;
    curH += stepH;
  }

  return clamp(1.0 - occ, 0.26, 1.0);
}

void main() {
  vec3 Ngeom = normalize(vNormal);
  vec3 T = normalize(vTangent - dot(vTangent, Ngeom) * Ngeom);
  vec3 B = cross(Ngeom, T);

  vec3 V = normalize(uCamPos - vWorldPos);
  vec3 L = normalize(uSunDir);

  vec2 ddx = dFdx(vUv);
  vec2 ddy = dFdy(vUv);

  vec2 uv = vUv;
  float pomShadow = 1.0;
  bool voxelWall = false;
  vec3 voxelNormalTS = vec3(0.0, 0.0, 1.0);
  float wallAo = 1.0;

  if (uPomDepth > 0.0005) {
    vec3 viewTS = normalize(vec3(dot(V, T), dot(V, B), dot(V, Ngeom)));
    vec3 lightTS = normalize(vec3(dot(L, T), dot(L, B), dot(L, Ngeom)));

    if (uVoxelGrid > 1.0) {
      VoxelHit hit = traceVoxelPom(vUv, viewTS, uPomDepth, uVoxelGrid);
      uv = (hit.cell + 0.5) / uVoxelGrid;
      pomShadow = traceVoxelShadow(hit, lightTS, uPomDepth, uVoxelGrid);
      voxelWall = hit.isWall;
      voxelNormalTS = hit.normalTS;
      if (hit.isWall) {
        // Clean, smooth subtle AO darkening toward the bottom of each voxel wall
        float hFrac = clamp(hit.hitHeight / max(hit.cellHeight, 0.001), 0.0, 1.0);
        wallAo = mix(0.74, 0.96, smoothstep(0.0, 1.0, hFrac));
      }
    } else {
      vec3 pomRes = parallaxOcclusionMapSmooth(vUv, viewTS, ddx, ddy, uPomDepth);
      uv = pomRes.xy;
      pomShadow = computeSmoothPomSelfShadow(uv, pomRes.z, lightTS, ddx, ddy, uPomDepth);
    }
  }

  vec3 albedoSrgb = (uVoxelGrid > 1.0 && uPomDepth > 0.0005)
    ? textureLod(uAlbedoMap, uv, 0.0).rgb
    : textureGrad(uAlbedoMap, uv, ddx, ddy).rgb;
  vec3 albedo = pow(max(albedoSrgb, vec3(0.0)), vec3(2.2));
  float roughness = clamp(
    (uVoxelGrid > 1.0 && uPomDepth > 0.0005)
      ? textureLod(uRoughnessMap, uv, 0.0).r
      : textureGrad(uRoughnessMap, uv, ddx, ddy).r,
    0.04,
    0.98
  );
  float ao = clamp(
    (uVoxelGrid > 1.0 && uPomDepth > 0.0005)
      ? textureLod(uAoMap, uv, 0.0).r
      : textureGrad(uAoMap, uv, ddx, ddy).r,
    0.15,
    1.0
  ) * wallAo;

  vec3 N;
  if (voxelWall) {
    // True crisp 3D voxel side-wall normal with slight upward ambient tilt
    vec3 wallN = T * voxelNormalTS.x + B * voxelNormalTS.y + Ngeom * 0.16;
    N = normalize(wallN);
  } else {
    vec3 mapN = ((uVoxelGrid > 1.0 && uPomDepth > 0.0005)
      ? textureLod(uNormalMap, uv, 0.0).rgb
      : textureGrad(uNormalMap, uv, ddx, ddy).rgb) * 2.0 - 1.0;
    mapN.xy *= uNormalStrength;
    mapN = normalize(mapN);
    N = normalize(T * mapN.x + B * mapN.y + Ngeom * mapN.z);
  }

  vec3 H = normalize(V + L);

  vec3 F0 = vec3(0.04);
  float NdotL = max(dot(N, L), 0.0);
  float NdotV = max(dot(N, V), 0.001);

  float D = distGGX(N, H, roughness);
  float G = geomSmith(N, V, L, roughness);
  vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

  vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
  vec3 kD = vec3(1.0) - F;
  vec3 direct = (kD * albedo / PI + spec) * uSunColor * NdotL * pomShadow;

  // Soft wrap subsurface glow for foliage catching direct sun
  float wrapNdotL = clamp((dot(N, L) + 0.35) / 1.35, 0.0, 1.0);
  vec3 foliageScatter = albedo * uSunColor * wrapNdotL * (0.04 + 0.08 * pomShadow) * ao;

  // Hemisphere sky / ground IBL approximation with crisp sky reflection on wet surfaces & rain puddles
  float hemi = N.y * 0.5 + 0.5;
  vec3 skyCol = vec3(0.46, 0.56, 0.68);
  vec3 groundCol = vec3(0.14, 0.16, 0.11);
  vec3 ambientIrr = mix(groundCol, skyCol, hemi) * 0.52;
  float glossBoost = 1.0 + smoothstep(0.24, 0.05, roughness) * 2.4;
  vec3 envFresnel = fresnelSchlick(NdotV, F0) * (1.0 - roughness) * 0.35 * glossBoost;
  vec3 ambient = (ambientIrr * albedo + skyCol * envFresnel) * ao;

  // Subtle cool rim light opposite the sun for 3D silhouette clarity
  vec3 rimL = normalize(vec3(-L.x, 0.45, -L.z));
  float rimNdotL = max(dot(N, rimL), 0.0);
  vec3 rim = albedo * vec3(0.32, 0.44, 0.54) * rimNdotL * 0.18 * ao;

  vec3 hdr = ambient + direct * 2.15 + foliageScatter + rim;
  vec3 mapped = acesToneMap(hdr);
  vec3 srgb = pow(mapped, vec3(1.0 / 2.2));
  fragColor = vec4(srgb, 1.0);
}
`;

interface MeshBuffers {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  indexCount: number;
}

function terrainHeightFn(x: number, z: number): number {
  const r2 = x * x + z * z;
  const mound = 0.24 * Math.exp(-r2 * 0.55);
  const wave1 = 0.085 * Math.sin(x * 1.9 + 0.4) * Math.cos(z * 1.7 - 0.3);
  const wave2 = 0.045 * Math.cos((x + z) * 2.8);
  const edgeRoll = -0.14 * Math.max(0, r2 - 1.35) * 0.35;
  return mound + wave1 + wave2 + edgeRoll - 0.08;
}

function buildGridGeometry(segs: number, size: number, rolling: boolean): {
  vertices: Float32Array;
  indices: Uint32Array;
} {
  const cols = segs + 1;
  const vertices = new Float32Array(cols * cols * 11);
  const indices = new Uint32Array(segs * segs * 6);
  const eps = size / segs;

  let vi = 0;
  for (let iz = 0; iz <= segs; iz++) {
    const v = iz / segs;
    const z = (v - 0.5) * size;
    for (let ix = 0; ix <= segs; ix++) {
      const u = ix / segs;
      const x = (u - 0.5) * size;
      const y = rolling ? terrainHeightFn(x, z) : 0;

      let nx = 0;
      let ny = 1;
      let nz = 0;
      let tx = 1;
      let ty = 0;
      let tz = 0;

      if (rolling) {
        const hL = terrainHeightFn(x - eps, z);
        const hR = terrainHeightFn(x + eps, z);
        const hD = terrainHeightFn(x, z - eps);
        const hU = terrainHeightFn(x, z + eps);
        const dHdx = (hR - hL) / (2 * eps);
        const dHdz = (hU - hD) / (2 * eps);

        const nLen = Math.hypot(-dHdx, 1, -dHdz) || 1;
        nx = -dHdx / nLen;
        ny = 1 / nLen;
        nz = -dHdz / nLen;

        const tLen = Math.hypot(1, dHdx, 0) || 1;
        tx = 1 / tLen;
        ty = dHdx / tLen;
        tz = 0;
      }

      vertices[vi++] = x;
      vertices[vi++] = y;
      vertices[vi++] = z;
      vertices[vi++] = nx;
      vertices[vi++] = ny;
      vertices[vi++] = nz;
      vertices[vi++] = tx;
      vertices[vi++] = ty;
      vertices[vi++] = tz;
      vertices[vi++] = u;
      vertices[vi++] = 1 - v;
    }
  }

  let ii = 0;
  for (let iz = 0; iz < segs; iz++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iz * cols + ix;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices[ii++] = a;
      indices[ii++] = c;
      indices[ii++] = b;
      indices[ii++] = b;
      indices[ii++] = c;
      indices[ii++] = d;
    }
  }

  return { vertices, indices };
}

function buildSphereGeometry(lonSegs: number, latSegs: number, radius: number): {
  vertices: Float32Array;
  indices: Uint32Array;
} {
  const cols = lonSegs + 1;
  const vertices = new Float32Array((latSegs + 1) * cols * 11);
  const indices = new Uint32Array(latSegs * lonSegs * 6);

  let vi = 0;
  for (let iy = 0; iy <= latSegs; iy++) {
    const v = iy / latSegs;
    const phi = v * Math.PI;
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);

    for (let ix = 0; ix <= lonSegs; ix++) {
      const u = ix / lonSegs;
      const theta = -u * Math.PI * 2;
      const sinTheta = Math.sin(theta);
      const cosTheta = Math.cos(theta);

      const nx = sinPhi * cosTheta;
      const ny = cosPhi;
      const nz = sinPhi * sinTheta;

      const tx = sinTheta;
      const ty = 0;
      const tz = -cosTheta;

      vertices[vi++] = nx * radius;
      vertices[vi++] = ny * radius;
      vertices[vi++] = nz * radius;
      vertices[vi++] = nx;
      vertices[vi++] = ny;
      vertices[vi++] = nz;
      vertices[vi++] = tx;
      vertices[vi++] = ty;
      vertices[vi++] = tz;
      vertices[vi++] = u * 2.0;
      vertices[vi++] = 1 - v;
    }
  }

  let ii = 0;
  for (let iy = 0; iy < latSegs; iy++) {
    for (let ix = 0; ix < lonSegs; ix++) {
      const a = iy * cols + ix;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices[ii++] = a;
      indices[ii++] = b;
      indices[ii++] = c;
      indices[ii++] = b;
      indices[ii++] = d;
      indices[ii++] = c;
    }
  }

  return { vertices, indices };
}

function createMeshBuffers(
  gl: WebGL2RenderingContext,
  data: { vertices: Float32Array; indices: Uint32Array }
): MeshBuffers {
  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  const ibo = gl.createBuffer();
  if (!vao || !vbo || !ibo) throw new Error('Failed to create 3D buffers');

  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, data.vertices, gl.STATIC_DRAW);

  const stride = 11 * 4;
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 3 * 4);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 6 * 4);
  gl.enableVertexAttribArray(3);
  gl.vertexAttribPointer(3, 2, gl.FLOAT, false, stride, 9 * 4);

  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.indices, gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  return { vao, vbo, ibo, indexCount: data.indices.length };
}

function compileProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const compile = (type: number, src: string) => {
    const sh = gl.createShader(type);
    if (!sh) throw new Error('Shader alloc failed');
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) || 'unknown';
      gl.deleteShader(sh);
      throw new Error(`3D PBR shader error: ${log}`);
    }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, vsSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  if (!prog) throw new Error('Program alloc failed');
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || 'unknown';
    gl.deleteProgram(prog);
    throw new Error(`3D PBR link error: ${log}`);
  }
  return prog;
}

function mat4Perspective(fovyRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1 / Math.tan(fovyRad / 2);
  const nf = 1 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

function mat4LookAt(
  eye: [number, number, number],
  center: [number, number, number],
  up: [number, number, number]
): Float32Array {
  let zx = eye[0] - center[0];
  let zy = eye[1] - center[1];
  let zz = eye[2] - center[2];
  const zLen = Math.hypot(zx, zy, zz) || 1;
  zx /= zLen;
  zy /= zLen;
  zz /= zLen;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  const xLen = Math.hypot(xx, xy, xz) || 1;
  xx /= xLen;
  xy /= xLen;
  xz /= xLen;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[3] = 0;
  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[7] = 0;
  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
  out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4Mul(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

const RELIEF_PRESETS = [
  { label: 'Flat', disp: 0.0, normal: 0.75 },
  { label: 'Subtle', disp: 0.05, normal: 1.0 },
  { label: 'Deep', disp: 0.12, normal: 1.35 },
] as const;

const POM_PRESETS = [
  { label: 'Off', depth: 0.0 },
  { label: 'Med', depth: 0.045 },
  { label: 'Deep', depth: 0.09 },
] as const;

export const Material3DPreview: React.FC<Material3DPreviewProps> = ({
  maps,
  tile,
  pixelated,
  pixelGridRes,
  sunAngle,
  sunElevation,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [meshType, setMeshType] = useState<PreviewMeshType>('terrain');
  const [repeat, setRepeat] = useState<1 | 2 | 3>(2);
  const [reliefIdx, setReliefIdx] = useState<number>(1);
  const [pomIdx, setPomIdx] = useState<number>(0);
  const [orbitSun, setOrbitSun] = useState<boolean>(false);

  const cameraRef = useRef({
    yaw: 0.58,
    pitch: 0.62,
    distance: 3.15,
    sunOrbitPhase: 0,
  });

  const resolvedVoxelGrid =
    pixelated && maps
      ? Math.min(2048, Math.max(16, pixelGridRes ?? maps.height.width))
      : 0;

  const stateRef = useRef({
    meshType,
    repeat,
    reliefIdx,
    pomIdx,
    orbitSun,
    sunAngle,
    sunElevation,
    voxelGrid: resolvedVoxelGrid,
  });
  stateRef.current = {
    meshType,
    repeat,
    reliefIdx,
    pomIdx,
    orbitSun,
    sunAngle,
    sunElevation,
    voxelGrid: resolvedVoxelGrid,
  };

  const glStateRef = useRef<{
    gl: WebGL2RenderingContext;
    prog: WebGLProgram;
    meshes: Record<PreviewMeshType, MeshBuffers>;
    textures: Record<'albedo' | 'normal' | 'height' | 'roughness' | 'ao', WebGLTexture>;
    hasMaps: boolean;
    needsRedraw: boolean;
  } | null>(null);

  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const dragRef = useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);
  const pinchRef = useRef<{ dist: number; distance: number } | null>(null);

  const requestRedraw = () => {
    if (glStateRef.current) {
      glStateRef.current.needsRedraw = true;
    }
  };

  // Initialize WebGL2 3D PBR renderer
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const gl = canvas.getContext('webgl2', {
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    if (!gl) return;

    let prog: WebGLProgram;
    let meshes: Record<PreviewMeshType, MeshBuffers>;
    try {
      prog = compileProgram(gl, PBR_3D_VS, PBR_3D_FS);
      meshes = {
        terrain: createMeshBuffers(gl, buildGridGeometry(72, 2.75, true)),
        sphere: createMeshBuffers(gl, buildSphereGeometry(72, 48, 1.05)),
        plane: createMeshBuffers(gl, buildGridGeometry(72, 2.55, false)),
      };
    } catch (err) {
      console.error(err);
      return;
    }

    const createTex = () => {
      const t = gl.createTexture();
      if (!t) throw new Error('Texture alloc failed');
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA,
        1,
        1,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        new Uint8Array([128, 128, 255, 255])
      );
      return t;
    };

    const textures = {
      albedo: createTex(),
      normal: createTex(),
      height: createTex(),
      roughness: createTex(),
      ao: createTex(),
    };

    glStateRef.current = {
      gl,
      prog,
      meshes,
      textures,
      hasMaps: false,
      needsRedraw: true,
    };

    const resize = () => {
      const rect = container.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(128, Math.round(rect.width * dpr));
      const h = Math.max(128, Math.round(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      if (glStateRef.current) glStateRef.current.needsRedraw = true;
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    let rafId = 0;
    let lastTime = performance.now();

    const uViewProj = gl.getUniformLocation(prog, 'uViewProj');
    const uHeightMap = gl.getUniformLocation(prog, 'uHeightMap');
    const uRepeat = gl.getUniformLocation(prog, 'uRepeat');
    const uDispScale = gl.getUniformLocation(prog, 'uDispScale');
    const uAlbedoMap = gl.getUniformLocation(prog, 'uAlbedoMap');
    const uNormalMap = gl.getUniformLocation(prog, 'uNormalMap');
    const uRoughnessMap = gl.getUniformLocation(prog, 'uRoughnessMap');
    const uAoMap = gl.getUniformLocation(prog, 'uAoMap');
    const uCamPos = gl.getUniformLocation(prog, 'uCamPos');
    const uSunDir = gl.getUniformLocation(prog, 'uSunDir');
    const uSunColor = gl.getUniformLocation(prog, 'uSunColor');
    const uNormalStrength = gl.getUniformLocation(prog, 'uNormalStrength');
    const uPomDepth = gl.getUniformLocation(prog, 'uPomDepth');
    const uVoxelGrid = gl.getUniformLocation(prog, 'uVoxelGrid');

    const renderLoop = (now: number) => {
      rafId = requestAnimationFrame(renderLoop);
      const st = glStateRef.current;
      if (!st || !st.hasMaps) return;

      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      const cfg = stateRef.current;
      if (cfg.orbitSun) {
        cameraRef.current.sunOrbitPhase += dt * 0.85;
        st.needsRedraw = true;
      }

      if (!st.needsRedraw) return;
      st.needsRedraw = false;

      const w = canvas.width;
      const h = canvas.height;
      gl.viewport(0, 0, w, h);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.disable(gl.CULL_FACE);
      gl.clearColor(0.038, 0.052, 0.044, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      const cam = cameraRef.current;
      const cosPitch = Math.cos(cam.pitch);
      const eye: [number, number, number] = [
        Math.sin(cam.yaw) * cosPitch * cam.distance,
        Math.sin(cam.pitch) * cam.distance,
        Math.cos(cam.yaw) * cosPitch * cam.distance,
      ];
      const proj = mat4Perspective((42 * Math.PI) / 180, w / Math.max(1, h), 0.1, 40.0);
      const view = mat4LookAt(eye, [0, cfg.meshType === 'terrain' ? 0.05 : 0, 0], [0, 1, 0]);
      const viewProj = mat4Mul(proj, view);

      const baseAz = (cfg.sunAngle * Math.PI) / 180 + (cfg.orbitSun ? cam.sunOrbitPhase : 0);
      const elev = Math.max(0.14, (cfg.sunElevation * Math.PI) / 180);
      const sunX = Math.cos(baseAz) * Math.cos(elev);
      const sunY = Math.sin(elev);
      const sunZ = Math.sin(baseAz) * Math.cos(elev);

      // Warm golden tint when sun is low, crisp daylight when high
      const lowFactor = 1.0 - Math.min(1, Math.max(0, (cfg.sunElevation - 12) / 50));
      const sunR = 1.0 + lowFactor * 0.12;
      const sunG = 0.96 - lowFactor * 0.18;
      const sunB = 0.88 - lowFactor * 0.34;

      const relief = RELIEF_PRESETS[cfg.reliefIdx] ?? RELIEF_PRESETS[1];
      const pom = POM_PRESETS[cfg.pomIdx] ?? POM_PRESETS[0];
      const mesh = st.meshes[cfg.meshType];
      const meshRepeat = cfg.meshType === 'sphere' ? Math.max(1, cfg.repeat * 0.75) : cfg.repeat;
      // Scale POM depth naturally with UV tiling so real-world grass depth stays consistent at 1x/2x/3x
      const effectivePomDepth = pom.depth * (meshRepeat / 2.0);
      // Soften raw vertex displacement slightly when POM is active so crisp pixel raymarching leads
      const effectiveDisp = pom.depth > 0 ? relief.disp * 0.5 : relief.disp;

      gl.useProgram(prog);
      gl.uniformMatrix4fv(uViewProj, false, viewProj);
      gl.uniform1f(uRepeat, meshRepeat);
      gl.uniform1f(uDispScale, effectiveDisp);
      gl.uniform3f(uCamPos, eye[0], eye[1], eye[2]);
      gl.uniform3f(uSunDir, sunX, sunY, sunZ);
      gl.uniform3f(uSunColor, sunR, sunG, sunB);
      gl.uniform1f(uNormalStrength, relief.normal);
      gl.uniform1f(uPomDepth, effectivePomDepth);
      gl.uniform1f(uVoxelGrid, cfg.voxelGrid);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, st.textures.albedo);
      gl.uniform1i(uAlbedoMap, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, st.textures.normal);
      gl.uniform1i(uNormalMap, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, st.textures.height);
      gl.uniform1i(uHeightMap, 2);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, st.textures.roughness);
      gl.uniform1i(uRoughnessMap, 3);

      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, st.textures.ao);
      gl.uniform1i(uAoMap, 4);

      gl.bindVertexArray(mesh.vao);
      gl.drawElements(gl.TRIANGLES, mesh.indexCount, gl.UNSIGNED_INT, 0);
      gl.bindVertexArray(null);
    };

    rafId = requestAnimationFrame(renderLoop);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      const st = glStateRef.current;
      if (st) {
        for (const m of Object.values(st.meshes)) {
          gl.deleteVertexArray(m.vao);
          gl.deleteBuffer(m.vbo);
          gl.deleteBuffer(m.ibo);
        }
        for (const t of Object.values(st.textures)) {
          gl.deleteTexture(t);
        }
        gl.deleteProgram(st.prog);
        glStateRef.current = null;
      }
    };
  }, []);

  // Upload updated PBR texture maps whenever the generator updates
  useEffect(() => {
    const st = glStateRef.current;
    if (!st || !maps) return;
    const { gl, textures } = st;

    const wrapMode = tile ? gl.REPEAT : gl.MIRRORED_REPEAT;
    const minFilter = pixelated ? gl.NEAREST : gl.LINEAR_MIPMAP_LINEAR;
    const magFilter = pixelated ? gl.NEAREST : gl.LINEAR;

    const upload = (tex: WebGLTexture, source: HTMLCanvasElement) => {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);
      if (!pixelated) {
        gl.generateMipmap(gl.TEXTURE_2D);
      }
    };

    upload(textures.albedo, maps.albedo);
    upload(textures.normal, maps.normal);
    upload(textures.height, maps.height);
    upload(textures.roughness, maps.roughness);
    upload(textures.ao, maps.ao);

    st.hasMaps = true;
    st.needsRedraw = true;
  }, [maps, tile, pixelated]);

  useEffect(() => {
    requestRedraw();
  }, [meshType, repeat, reliefIdx, pomIdx, orbitSun, sunAngle, sunElevation, resolvedVoxelGrid]);

  // Wheel zoom
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const cam = cameraRef.current;
      cam.distance = Math.min(5.8, Math.max(1.75, cam.distance * Math.exp(e.deltaY * 0.0014)));
      requestRedraw();
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest('button')) return;
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2) {
      const pts = Array.from(pointersRef.current.values());
      pinchRef.current = {
        dist: Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1,
        distance: cameraRef.current.distance,
      };
      dragRef.current = null;
    } else if (pointersRef.current.size === 1) {
      dragRef.current = {
        x: e.clientX,
        y: e.clientY,
        yaw: cameraRef.current.yaw,
        pitch: cameraRef.current.pitch,
      };
      pinchRef.current = null;
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!pointersRef.current.has(e.pointerId)) return;
    e.stopPropagation();
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2 && pinchRef.current) {
      const pts = Array.from(pointersRef.current.values());
      const curDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
      cameraRef.current.distance = Math.min(
        5.8,
        Math.max(1.75, pinchRef.current.distance * (pinchRef.current.dist / curDist))
      );
      requestRedraw();
    } else if (pointersRef.current.size === 1 && dragRef.current) {
      const dx = e.clientX - dragRef.current.x;
      const dy = e.clientY - dragRef.current.y;
      cameraRef.current.yaw = dragRef.current.yaw - dx * 0.008;
      cameraRef.current.pitch = Math.min(
        1.48,
        Math.max(0.12, dragRef.current.pitch + dy * 0.007)
      );
      requestRedraw();
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size === 0) {
      dragRef.current = null;
      pinchRef.current = null;
    }
  };

  const resetCamera = () => {
    cameraRef.current.yaw = 0.58;
    cameraRef.current.pitch = 0.62;
    cameraRef.current.distance = 3.15;
    requestRedraw();
  };

  const btnBase =
    'inline-flex cursor-pointer items-center gap-1 rounded-[5px] px-2 py-1 text-[11px] font-medium transition whitespace-nowrap';

  return (
    <div
      ref={containerRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onDoubleClick={(e) => {
        if ((e.target as HTMLElement).closest('button')) return;
        resetCamera();
      }}
      className="absolute inset-0 z-10 cursor-grab touch-none select-none overflow-hidden bg-[#0a0e0b] active:cursor-grabbing"
    >
      <canvas ref={canvasRef} className="block h-full w-full" />

      {/* Bottom Interactive 3D Material Studio HUD */}
      <div className="pointer-events-none absolute inset-x-0 bottom-3 z-20 flex justify-center px-3">
        <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-1 rounded-[9px] border border-[#223028] bg-[#0e1411]/90 p-1 shadow-[0_12px_32px_rgba(0,0,0,0.65)] backdrop-blur-md">
          {/* Mesh Switcher */}
          <div className="inline-flex items-center gap-0.5 rounded-[6px] bg-[#090d0b] p-0.5">
            {(
              [
                { id: 'terrain', label: 'Terrain', icon: Mountain },
                { id: 'sphere', label: 'Sphere', icon: Globe },
                { id: 'plane', label: 'Plane', icon: Square },
              ] as const
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setMeshType(id)}
                className={[
                  btnBase,
                  meshType === id
                    ? 'bg-[#66b858]/20 text-[#8fe082]'
                    : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
                ].join(' ')}
              >
                <Icon className="h-3 w-3" />
                <span>{label}</span>
              </button>
            ))}
          </div>

          <div className="mx-0.5 hidden h-4 w-px bg-[#223028] sm:block" />

          {/* Tile Repeat */}
          <div className="inline-flex items-center gap-0.5 rounded-[6px] bg-[#090d0b] p-0.5">
            {([1, 2, 3] as const).map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => setRepeat(r)}
                className={[
                  'cursor-pointer rounded-[5px] px-1.5 py-1 font-mono text-[11px] tabular-nums transition',
                  repeat === r
                    ? 'bg-[#66b858]/20 text-[#8fe082]'
                    : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
                ].join(' ')}
                title={`Tile repeat ${r}×${r}`}
              >
                {r}×
              </button>
            ))}
          </div>

          <div className="mx-0.5 hidden h-4 w-px bg-[#223028] sm:block" />

          {/* Displacement / Relief Depth */}
          <button
            type="button"
            onClick={() => setReliefIdx((i) => (i + 1) % RELIEF_PRESETS.length)}
            className={`${btnBase} border border-[#1f2b24] bg-[#131917] text-[#c7d6cc] hover:border-[#2d3e34] hover:text-[#e3ebe5]`}
            title="Cycle 3D mesh displacement & normal strength"
          >
            <span>Relief:</span>
            <span className="font-mono text-[#82d474]">{RELIEF_PRESETS[reliefIdx].label}</span>
          </button>

          {/* Parallax Occlusion Mapping (POM) Preview Toggle */}
          <button
            type="button"
            onClick={() => setPomIdx((i) => (i + 1) % POM_PRESETS.length)}
            className={[
              btnBase,
              'border',
              pomIdx > 0
                ? 'border-[#66b858]/55 bg-[#66b858]/18 text-[#92e084]'
                : 'border-[#1f2b24] bg-[#131917] text-[#9cb0a3] hover:border-[#2d3e34] hover:text-[#e3ebe5]',
            ].join(' ')}
            title="Parallax Occlusion Mapping + micro self-shadowing preview (uses the exported Height map)"
          >
            <Layers className="h-3 w-3" />
            <span>POM:</span>
            <span className="font-mono">{POM_PRESETS[pomIdx].label}</span>
          </button>

          {/* Orbit Sun Light */}
          <button
            type="button"
            onClick={() => setOrbitSun((v) => !v)}
            className={[
              btnBase,
              'border',
              orbitSun
                ? 'border-[#d4a858]/50 bg-[#d4a858]/16 text-[#f0cb7e]'
                : 'border-[#1f2b24] bg-[#131917] text-[#9cb0a3] hover:border-[#2d3e34] hover:text-[#e3ebe5]',
            ].join(' ')}
            title="Orbit sun light around material to inspect normal and roughness"
          >
            <Sun className="h-3 w-3" />
            <span>Orbit Sun</span>
          </button>

          {/* Reset Camera */}
          <button
            type="button"
            onClick={resetCamera}
            className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-[5px] text-[#8a9b90] transition hover:bg-white/[0.06] hover:text-[#e3ebe5]"
            title="Reset 3D camera"
            aria-label="Reset 3D camera"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
        </div>
      </div>
    </div>
  );
};
