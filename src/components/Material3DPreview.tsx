import React, { useEffect, useRef, useState } from 'react';
import {
  Box,
  Cloud,
  Globe,
  Grid3x3,
  Hexagon,
  Layers,
  Moon,
  Mountain,
  RectangleHorizontal,
  RotateCcw,
  Sparkles,
  Square,
  Sun,
  Sunrise,
  Thermometer,
} from 'lucide-react';
import type { PbrMapChannel } from '../engine/schema';
import type { PbrSnapshotSet } from '../engine/webglGrassEngine';

export type PreviewMeshType = 'terrain' | 'sphere' | 'plane' | 'cube' | 'slab' | 'rock';
export type LightingEnvType = 'studio' | 'golden' | 'overcast' | 'night';

const ALL_MAPS_ENABLED: Record<PbrMapChannel, boolean> = {
  albedo: true,
  normal: true,
  height: true,
  roughness: true,
  ao: true,
};

interface Material3DPreviewProps {
  maps: PbrSnapshotSet | null;
  enabledMaps?: Record<PbrMapChannel, boolean>;
  tile: boolean;
  pixelated: boolean;
  pixelGridRes?: number;
  sunAngle: number;
  sunElevation: number;
  /** Normalized 0..1 Frost & Snow amount for dynamic 3D crystal glitter & ice Fresnel sheen */
  frostSnow?: number;
  /** Optional pre-baked 5-map PBR animation loop frames for real-time 3D playback */
  animFrames?: PbrSnapshotSet[] | null;
  /** Active baked frame index during 3D animation playback */
  animFrameIndex?: number;
  /** True when 3D animation playback / scrub pose is active */
  animActive?: boolean;
  /** Optional interactive HUD bar stacked cleanly above the 3D studio controls */
  hudOverlaySlot?: React.ReactNode;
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
uniform float uUseTriplanar;
uniform float uTriScale;

out vec3 vWorldPos;
out vec3 vObjPos;
out vec3 vNormal;
out vec3 vTangent;
out vec2 vUv;

void main() {
  vec2 uv = aUv * uRepeat;
  float h;
  if (uUseTriplanar > 0.5) {
    vec3 sn = normalize(aNormal);
    vec3 triW = pow(abs(sn), vec3(10.0));
    triW /= max(0.0001, triW.x + triW.y + triW.z);
    float sx = sn.x >= 0.0 ? 1.0 : -1.0;
    float sy = sn.y >= 0.0 ? 1.0 : -1.0;
    float sz = sn.z >= 0.0 ? 1.0 : -1.0;
    vec2 uvX = vec2(-sx * aPos.z, aPos.y) * uTriScale + 0.5;
    vec2 uvY = vec2(aPos.x, -sy * aPos.z) * uTriScale + 0.5;
    vec2 uvZ = vec2(sz * aPos.x, aPos.y) * uTriScale + 0.5;
    h =
      textureLod(uHeightMap, uvX, 0.0).r * triW.x +
      textureLod(uHeightMap, uvY, 0.0).r * triW.y +
      textureLod(uHeightMap, uvZ, 0.0).r * triW.z;
  } else {
    h = textureLod(uHeightMap, uv, 0.0).r;
  }

  vec3 displaced = aPos + aNormal * ((h - 0.5) * uDispScale);

  vWorldPos = displaced;
  vObjPos = aPos;
  vNormal = normalize(aNormal);
  vTangent = normalize(aTangent);
  vUv = uv;

  gl_Position = uViewProj * vec4(displaced, 1.0);
}
`;

const PBR_3D_FS = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vObjPos;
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
uniform float uRepeat;
uniform float uUseTriplanar;
uniform float uTriScale;
uniform float uNormalStrength;
uniform float uPomDepth;
uniform float uVoxelGrid;
uniform float uFrostSnow;
uniform int uLightingEnv;
uniform float uShowHeatmap;
uniform float uEnableAlbedo;
uniform float uEnableNormal;
uniform float uEnableRoughness;
uniform float uEnableAo;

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

// Exact 2D Amanatides-Woo DDA raymarch for low-resolution / voxel heightfields:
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

// Smooth Parallax Occlusion Mapping (96 adaptive layers + IGN jitter + 6-step binary search)
// Returns vec3(displacedUv.x, displacedUv.y, hitHeight)
vec3 parallaxOcclusionMapSmooth(vec2 uv, vec3 viewTS, vec2 ddx, vec2 ddy, float depthScale) {
  float absVz = abs(viewTS.z);
  float numLayers = floor(mix(96.0, 28.0, clamp(absVz, 0.0, 1.0)));
  float layerDepth = 1.0 / numLayers;

  vec2 maxShift = (viewTS.xy / max(absVz, 0.28)) * depthScale;
  vec2 deltaUv = maxShift / numLayers;

  // Sub-layer IGN jitter breaks up coherent horizontal layer slicing on steep blade edges
  float jitter = interleavedGradientNoise(gl_FragCoord.xy);
  vec2 curUv = uv - deltaUv * jitter;
  float curLayerDepth = layerDepth * jitter;
  float curHeight = textureGrad(uHeightMap, curUv, ddx, ddy).r;
  float curMapDepth = 1.0 - curHeight;

  vec2 prevUv = uv;
  float prevLayerDepth = 0.0;

  for (int i = 0; i < 96; i++) {
    if (curLayerDepth >= curMapDepth || float(i) >= numLayers) break;
    prevUv = curUv;
    prevLayerDepth = curLayerDepth;
    curUv -= deltaUv;
    curLayerDepth += layerDepth;
    curHeight = textureGrad(uHeightMap, curUv, ddx, ddy).r;
    curMapDepth = 1.0 - curHeight;
  }

  // 6 binary-search refinement steps for smooth, artifact-free intersection even at high POM depth
  vec2 loUv = prevUv;
  vec2 hiUv = curUv;
  float loDepth = prevLayerDepth;
  float hiDepth = curLayerDepth;

  for (int j = 0; j < 6; j++) {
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

  const int STEPS = 18;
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

vec3 hash32Snow(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yxz + 33.33);
  return fract((p3.xxy + p3.yzz) * p3.zyx);
}

// Physical 3D micro-facet snow & frost crystal glitter:
// Individual microscopic ice facets flash crisp diamond glints as camera V or sun L moves!
vec3 eval3DSnowGlitter(
  vec2 uv,
  vec2 ddx,
  vec2 ddy,
  vec3 T,
  vec3 B,
  vec3 N,
  vec3 V,
  vec3 L,
  float snowMask,
  float pomShadow
) {
  if (snowMask <= 0.01) return vec3(0.0);
  float derivMag = length(ddx) + length(ddy);
  float distFade = 1.0 - smoothstep(0.008, 0.032, derivMag);
  if (distFade <= 0.01) return vec3(0.0);

  vec3 H = normalize(V + L);
  float sunFace = smoothstep(0.03, 0.26, max(dot(N, L), 0.0));
  float directGate = sunFace * (0.18 + 0.82 * pomShadow);
  vec3 glitter = vec3(0.0);

  // Layer 1: Primary sunlit micro-crystals (snaps to voxel cells at low resolutions)
  float gridA = uVoxelGrid > 1.0 ? uVoxelGrid : 168.0;
  vec2 cellA = floor(fract(uv) * gridA);
  vec3 hA = hash32Snow(cellA + vec2(11.7, 37.3));
  if (hA.z > 0.62) {
    float ang = hA.x * 6.2831853;
    float tilt = 0.14 + hA.y * 0.72;
    vec3 facetN = normalize(T * (cos(ang) * tilt) + B * (sin(ang) * tilt) + N);
    float align = max(dot(facetN, H), 0.0);
    float sunFlash = pow(align, 110.0) * 2.2 * directGate;
    vec3 rFacet = reflect(-V, facetN);
    float skyFlash = pow(max(rFacet.y, 0.0), 48.0) * 0.14;
    vec3 tint = mix(vec3(0.76, 0.91, 1.0), vec3(1.0, 0.97, 0.90), fract(hA.x * 7.3 + hA.y * 3.1));
    glitter += tint * (sunFlash * uSunColor + vec3(0.70, 0.84, 1.0) * skyFlash);
  }

  // Layer 2: Ultra-fine pinpoint diamond dust facets (high-resolution smooth mode)
  if (uVoxelGrid <= 1.0) {
    const float gridB = 312.0;
    vec2 cellB = floor(fract(uv) * gridB);
    vec3 hB = hash32Snow(cellB + vec2(91.3, 19.1));
    if (hB.z > 0.66) {
      float ang = hB.x * 6.2831853;
      float tilt = 0.12 + hB.y * 0.78;
      vec3 facetN = normalize(T * (cos(ang) * tilt) + B * (sin(ang) * tilt) + N);
      float align = max(dot(facetN, H), 0.0);
      float sunFlash = pow(align, 190.0) * 2.8 * directGate;
      vec3 tint = mix(vec3(0.80, 0.93, 1.0), vec3(1.0, 0.98, 0.92), fract(hB.y * 9.7 + hB.x * 5.3));
      glitter += tint * sunFlash * uSunColor;
    }
  }

  return glitter * snowMask * distFade;
}

struct SurfaceSample {
  vec3 albedo;
  float roughness;
  float ao;
  vec3 normalW;
  float pomShadow;
  float waterSmooth;
  vec3 snowGlint;
  float height;
};

vec3 evalHeightHeatmap(float h) {
  float t = clamp(h, 0.0, 1.0);
  vec3 c0 = vec3(0.06, 0.11, 0.24);
  vec3 c1 = vec3(0.09, 0.44, 0.50);
  vec3 c2 = vec3(0.22, 0.74, 0.44);
  vec3 c3 = vec3(0.92, 0.77, 0.27);
  vec3 c4 = vec3(0.99, 0.96, 0.88);
  vec3 col = t < 0.25
    ? mix(c0, c1, t * 4.0)
    : (t < 0.50
      ? mix(c1, c2, (t - 0.25) * 4.0)
      : (t < 0.75
        ? mix(c2, c3, (t - 0.50) * 4.0)
        : mix(c3, c4, (t - 0.75) * 4.0)));
  // Subtle topographic elevation contour lines
  float band = fract(t * 10.0);
  float fw = max(fwidth(t * 10.0), 0.02);
  float line = 1.0 - smoothstep(0.0, fw * 1.4, min(band, 1.0 - band));
  return mix(col, vec3(0.03, 0.06, 0.09), line * 0.28);
}

SurfaceSample evalPlanarSurface(
  vec2 baseUv,
  vec2 ddx,
  vec2 ddy,
  vec3 T,
  vec3 B,
  vec3 Ngeom,
  vec3 V,
  vec3 L
) {
  vec2 uv = baseUv;
  float pomShadow = 1.0;
  bool voxelWall = false;
  vec3 voxelNormalTS = vec3(0.0, 0.0, 1.0);
  float wallAo = 1.0;

  if (uPomDepth > 0.0005) {
    vec3 viewTS = normalize(vec3(dot(V, T), dot(V, B), dot(V, Ngeom)));
    vec3 lightTS = normalize(vec3(dot(L, T), dot(L, B), dot(L, Ngeom)));

    if (uVoxelGrid > 1.0) {
      VoxelHit hit = traceVoxelPom(baseUv, viewTS, uPomDepth, uVoxelGrid);
      uv = (hit.cell + 0.5) / uVoxelGrid;
      pomShadow = traceVoxelShadow(hit, lightTS, uPomDepth, uVoxelGrid);
      voxelWall = hit.isWall;
      voxelNormalTS = hit.normalTS;
      if (hit.isWall) {
        float hFrac = clamp(hit.hitHeight / max(hit.cellHeight, 0.001), 0.0, 1.0);
        wallAo = mix(0.74, 0.96, smoothstep(0.0, 1.0, hFrac));
      }
    } else {
      vec3 pomRes = parallaxOcclusionMapSmooth(baseUv, viewTS, ddx, ddy, uPomDepth);
      uv = pomRes.xy;
      pomShadow = computeSmoothPomSelfShadow(uv, pomRes.z, lightTS, ddx, ddy, uPomDepth);
    }
  }

  bool useVoxelLod = (uVoxelGrid > 1.0 && uPomDepth > 0.0005);
  vec3 albedo = vec3(0.32);
  if (uEnableAlbedo > 0.5) {
    vec3 albedoSrgb = useVoxelLod
      ? textureLod(uAlbedoMap, uv, 0.0).rgb
      : textureGrad(uAlbedoMap, uv, ddx, ddy).rgb;
    albedo = pow(max(albedoSrgb, vec3(0.0)), vec3(2.2));
  }
  float surfHeight = useVoxelLod
    ? textureLod(uHeightMap, uv, 0.0).r
    : textureGrad(uHeightMap, uv, ddx, ddy).r;
  float roughness = 0.72;
  if (uEnableRoughness > 0.5) {
    roughness = clamp(
      useVoxelLod
        ? textureLod(uRoughnessMap, uv, 0.0).r
        : textureGrad(uRoughnessMap, uv, ddx, ddy).r,
      0.03,
      0.98
    );
  }
  float ao = wallAo;
  if (uEnableAo > 0.5) {
    ao = clamp(
      useVoxelLod
        ? textureLod(uAoMap, uv, 0.0).r
        : textureGrad(uAoMap, uv, ddx, ddy).r,
      0.15,
      1.0
    ) * wallAo;
  }

  float waterSmooth = uEnableRoughness > 0.5 ? (1.0 - smoothstep(0.045, 0.13, roughness)) : 0.0;
  vec3 normalW;
  if (voxelWall) {
    vec3 wallN = T * voxelNormalTS.x + B * voxelNormalTS.y + Ngeom * 0.16;
    normalW = normalize(wallN);
  } else if (uEnableNormal < 0.5) {
    normalW = Ngeom;
  } else {
    vec3 mapN = (useVoxelLod
      ? textureLod(uNormalMap, uv, 0.0).rgb
      : textureGrad(uNormalMap, uv, ddx, ddy).rgb) * 2.0 - 1.0;
    // Keep level standing water calm & gently rippled even at high relief normal strength
    float effNormalStr = mix(uNormalStrength, min(uNormalStrength, 0.80), waterSmooth);
    mapN.xy *= effNormalStr;
    mapN = normalize(mapN);
    normalW = normalize(T * mapN.x + B * mapN.y + Ngeom * mapN.z);
  }

  vec3 snowGlint = vec3(0.0);
  if (uEnableAlbedo > 0.5 && uFrostSnow > 0.005) {
    float luma = dot(albedo, vec3(0.299, 0.587, 0.114));
    float maxC = max(albedo.r, max(albedo.g, albedo.b));
    float minC = min(albedo.r, min(albedo.g, albedo.b));
    float sat = (maxC - minC) / max(maxC, 0.001);
    // Cool bright snow, frosted blade tips & frozen ice sheets catch live view-angle crystal glints
    float coolBias = smoothstep(-0.04, 0.05, albedo.b - albedo.r * 0.88);
    float snowMask = smoothstep(0.15, 0.44, luma)
      * (1.0 - smoothstep(0.16, 0.40, sat))
      * (0.45 + 0.55 * coolBias)
      * smoothstep(0.02, 0.22, uFrostSnow)
      * (1.0 - waterSmooth * 0.55);
    snowGlint = eval3DSnowGlitter(uv, ddx, ddy, T, B, normalW, V, L, snowMask, pomShadow);
  }

  SurfaceSample s;
  s.albedo = albedo;
  s.roughness = roughness;
  s.ao = ao;
  s.normalW = normalW;
  s.pomShadow = pomShadow;
  s.waterSmooth = waterSmooth;
  s.snowGlint = snowGlint;
  s.height = surfHeight;
  return s;
}

void main() {
  vec3 Ngeom = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorldPos);
  vec3 L = normalize(uSunDir);

  // Compute screen-space derivatives in uniform control flow for GLSL ES 3.00 compliance
  vec2 ddxUv = dFdx(vUv);
  vec2 ddyUv = dFdy(vUv);
  float triScale = uTriScale;
  vec3 dPdx = dFdx(vObjPos) * triScale;
  vec3 dPdy = dFdy(vObjPos) * triScale;

  vec3 albedo = vec3(0.0);
  float roughness = 0.7;
  float ao = 1.0;
  vec3 N = Ngeom;
  float pomShadow = 1.0;
  float waterSmooth = 0.0;
  vec3 snowGlint = vec3(0.0);
  float surfHeight = 0.5;

  if (uUseTriplanar > 0.5) {
    // Seamless, pole-free triplanar projection across closed 3D meshes (Sphere, Cube, Slab, Rock)
    vec3 triW = pow(abs(Ngeom), vec3(10.0));
    triW /= max(0.0001, triW.x + triW.y + triW.z);

    float sx = Ngeom.x >= 0.0 ? 1.0 : -1.0;
    float sy = Ngeom.y >= 0.0 ? 1.0 : -1.0;
    float sz = Ngeom.z >= 0.0 ? 1.0 : -1.0;

    vec3 accAlbedo = vec3(0.0);
    float accRough = 0.0;
    float accAo = 0.0;
    vec3 accN = vec3(0.0);
    float accShadow = 0.0;
    float accWater = 0.0;
    vec3 accGlint = vec3(0.0);
    float accHeight = 0.0;
    float wSum = 0.0;

    if (triW.x > 0.004) {
      vec2 uvX = vec2(-sx * vObjPos.z, vObjPos.y) * triScale + 0.5;
      vec2 ddxX = vec2(-sx * dPdx.z, dPdx.y);
      vec2 ddyX = vec2(-sx * dPdy.z, dPdy.y);
      vec3 rawTx = vec3(0.0, 0.0, -sx);
      vec3 Tx = normalize(rawTx - dot(rawTx, Ngeom) * Ngeom);
      vec3 Bx = cross(Ngeom, Tx);
      SurfaceSample sX = evalPlanarSurface(uvX, ddxX, ddyX, Tx, Bx, Ngeom, V, L);
      accAlbedo += sX.albedo * triW.x;
      accRough += sX.roughness * triW.x;
      accAo += sX.ao * triW.x;
      accN += sX.normalW * triW.x;
      accShadow += sX.pomShadow * triW.x;
      accWater += sX.waterSmooth * triW.x;
      accGlint += sX.snowGlint * triW.x;
      accHeight += sX.height * triW.x;
      wSum += triW.x;
    }

    if (triW.y > 0.004) {
      vec2 uvY = vec2(vObjPos.x, -sy * vObjPos.z) * triScale + 0.5;
      vec2 ddxY = vec2(dPdx.x, -sy * dPdx.z);
      vec2 ddyY = vec2(dPdy.x, -sy * dPdy.z);
      vec3 rawTy = vec3(1.0, 0.0, 0.0);
      vec3 Ty = normalize(rawTy - dot(rawTy, Ngeom) * Ngeom);
      vec3 By = cross(Ngeom, Ty);
      SurfaceSample sY = evalPlanarSurface(uvY, ddxY, ddyY, Ty, By, Ngeom, V, L);
      accAlbedo += sY.albedo * triW.y;
      accRough += sY.roughness * triW.y;
      accAo += sY.ao * triW.y;
      accN += sY.normalW * triW.y;
      accShadow += sY.pomShadow * triW.y;
      accWater += sY.waterSmooth * triW.y;
      accGlint += sY.snowGlint * triW.y;
      accHeight += sY.height * triW.y;
      wSum += triW.y;
    }

    if (triW.z > 0.004) {
      vec2 uvZ = vec2(sz * vObjPos.x, vObjPos.y) * triScale + 0.5;
      vec2 ddxZ = vec2(sz * dPdx.x, dPdx.y);
      vec2 ddyZ = vec2(sz * dPdy.x, dPdy.y);
      vec3 rawTz = vec3(sz, 0.0, 0.0);
      vec3 Tz = normalize(rawTz - dot(rawTz, Ngeom) * Ngeom);
      vec3 Bz = cross(Ngeom, Tz);
      SurfaceSample sZ = evalPlanarSurface(uvZ, ddxZ, ddyZ, Tz, Bz, Ngeom, V, L);
      accAlbedo += sZ.albedo * triW.z;
      accRough += sZ.roughness * triW.z;
      accAo += sZ.ao * triW.z;
      accN += sZ.normalW * triW.z;
      accShadow += sZ.pomShadow * triW.z;
      accWater += sZ.waterSmooth * triW.z;
      accGlint += sZ.snowGlint * triW.z;
      accHeight += sZ.height * triW.z;
      wSum += triW.z;
    }

    float invW = 1.0 / max(wSum, 0.0001);
    albedo = accAlbedo * invW;
    roughness = accRough * invW;
    ao = accAo * invW;
    N = normalize(accN);
    pomShadow = accShadow * invW;
    waterSmooth = accWater * invW;
    snowGlint = accGlint * invW;
    surfHeight = accHeight * invW;
  } else {
    vec3 T = normalize(vTangent - dot(vTangent, Ngeom) * Ngeom);
    vec3 B = cross(Ngeom, T);
    SurfaceSample s = evalPlanarSurface(vUv, ddxUv, ddyUv, T, B, Ngeom, V, L);
    albedo = s.albedo;
    roughness = s.roughness;
    ao = s.ao;
    N = s.normalW;
    pomShadow = s.pomShadow;
    waterSmooth = s.waterSmooth;
    snowGlint = s.snowGlint;
    surfHeight = s.height;
  }

  // Height Heatmap Inspection Overlay
  if (uShowHeatmap > 0.5) {
    vec3 heatCol = evalHeightHeatmap(surfHeight);
    float ndl = max(dot(N, L), 0.0);
    float shade = (0.64 + 0.36 * ndl) * (0.72 + 0.28 * ao);
    fragColor = vec4(clamp(heatCol * shade, 0.0, 1.0), 1.0);
    return;
  }

  // Switchable Lighting Environment IBL & directional energy balance
  vec3 effSunCol = uSunColor;
  float directBoost = 2.15;
  vec3 skyCol = vec3(0.46, 0.56, 0.68);
  vec3 groundCol = vec3(0.14, 0.16, 0.11);
  float ambScale = 0.52;
  vec3 reflHorizon = vec3(0.68, 0.77, 0.84);
  vec3 reflZenith = vec3(0.22, 0.38, 0.60);
  vec3 cloudCol = vec3(0.86, 0.90, 0.94);
  float cloudAmt = 0.34;
  vec3 rimCol = vec3(0.32, 0.44, 0.54);
  float rimAmt = 0.18;

  if (uLightingEnv == 1) {
    // Golden Hour: warm raking amber sunlight + peach horizon + twilight-blue zenith
    effSunCol = vec3(1.18, 0.72, 0.36);
    directBoost = 2.35;
    skyCol = vec3(0.56, 0.42, 0.34);
    groundCol = vec3(0.18, 0.12, 0.08);
    ambScale = 0.48;
    reflHorizon = vec3(0.95, 0.58, 0.32);
    reflZenith = vec3(0.16, 0.24, 0.46);
    cloudCol = vec3(0.98, 0.74, 0.52);
    cloudAmt = 0.38;
    rimCol = vec3(0.36, 0.42, 0.62);
    rimAmt = 0.22;
  } else if (uLightingEnv == 2) {
    // Overcast: soft diffused sky dome, gentle directional fill, rich ambient bounce
    effSunCol = vec3(0.86, 0.90, 0.94);
    directBoost = 0.92;
    skyCol = vec3(0.66, 0.72, 0.76);
    groundCol = vec3(0.22, 0.24, 0.21);
    ambScale = 0.92;
    reflHorizon = vec3(0.76, 0.80, 0.84);
    reflZenith = vec3(0.54, 0.60, 0.66);
    cloudCol = vec3(0.86, 0.89, 0.92);
    cloudAmt = 0.62;
    rimCol = vec3(0.54, 0.60, 0.65);
    rimAmt = 0.14;
  } else if (uLightingEnv == 3) {
    // Moonlit Night: crisp silver-blue key light, deep indigo sky, luminous cool rim
    effSunCol = vec3(0.46, 0.64, 0.96);
    directBoost = 1.28;
    skyCol = vec3(0.10, 0.16, 0.30);
    groundCol = vec3(0.03, 0.04, 0.06);
    ambScale = 0.46;
    reflHorizon = vec3(0.16, 0.26, 0.44);
    reflZenith = vec3(0.03, 0.06, 0.15);
    cloudCol = vec3(0.24, 0.34, 0.52);
    cloudAmt = 0.22;
    rimCol = vec3(0.34, 0.54, 0.88);
    rimAmt = 0.32;
  }

  vec3 H = normalize(V + L);

  // Frozen puddle ice (cool glossy dielectric) shares crisp Fresnel winter-sky reflection with liquid water
  float iceSmooth = (1.0 - smoothstep(0.08, 0.34, roughness))
    * smoothstep(0.06, 0.28, uFrostSnow)
    * smoothstep(-0.02, 0.06, albedo.b - albedo.r * 0.90)
    * (1.0 - waterSmooth);
  float waterOrIce = clamp(waterSmooth + iceSmooth * 0.72, 0.0, 1.0);

  // Physical dielectric water/ice F0 (~0.02) vs matte foliage/soil (0.04)
  vec3 F0 = mix(vec3(0.04), vec3(0.02), waterOrIce);
  float NdotL = max(dot(N, L), 0.0);
  float NdotV = max(dot(N, V), 0.001);

  float D = distGGX(N, H, roughness);
  float G = geomSmith(N, V, L, roughness);
  vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

  vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
  vec3 kD = vec3(1.0) - F;
  vec3 direct = (kD * albedo / PI + spec) * effSunCol * NdotL * pomShadow;

  // Soft wrap subsurface glow for foliage catching direct sun (suppressed on open standing water/ice)
  float foliageMask = 1.0 - waterOrIce;
  float wrapNdotL = clamp((dot(N, L) + 0.35) / 1.35, 0.0, 1.0);
  vec3 foliageScatter = albedo * effSunCol * wrapNdotL * (0.04 + 0.08 * pomShadow) * ao * foliageMask;

  // Hemisphere sky / ground IBL with physically grounded water & ice Fresnel sky, cloud & sun-glint reflection
  float hemi = N.y * 0.5 + 0.5;
  vec3 ambientIrr = mix(groundCol, skyCol, hemi) * ambScale;

  vec3 R = reflect(-V, N);
  float rUp = clamp(R.y, 0.0, 1.0);
  float rSun = max(dot(R, L), 0.0);
  vec3 reflSky = mix(reflHorizon, reflZenith, pow(rUp, 0.62));
  // Subtle procedural drifting sky clouds reflected across calm puddles & frozen ice as camera orbits
  float skyCloudBand = smoothstep(
    0.12,
    0.72,
    0.5 + 0.28 * sin(R.x * 5.2 + R.z * 3.1) + 0.22 * cos(R.z * 4.4 - R.x * 2.8)
  ) * smoothstep(0.06, 0.45, rUp);
  reflSky = mix(reflSky, cloudCol, skyCloudBand * cloudAmt);
  // Atmospheric sun halo & crisp solar reflection disc on grazing water/ice
  float sunHaloMul = uLightingEnv == 2 ? 0.22 : (uLightingEnv == 3 ? 0.55 : 1.0);
  reflSky += effSunCol * (pow(rSun, 7.0) * 0.42 + pow(rSun, 96.0) * 1.45 * pomShadow) * sunHaloMul;

  vec3 waterEnv = mix(groundCol * 0.45, reflSky, smoothstep(-0.08, 0.14, R.y));
  vec3 envReflCol = mix(skyCol, waterEnv, waterOrIce);

  vec3 viewFresnel = fresnelSchlick(NdotV, F0);
  float dryGlossBoost = 1.0 + (1.0 - smoothstep(0.05, 0.24, roughness)) * 1.9;
  vec3 dryEnvWeight = viewFresnel * (1.0 - roughness) * 0.34 * dryGlossBoost;
  // Water & clear ice use true view-angle Fresnel (clear looking straight down, mirror-like at grazing angles)
  vec3 waterEnvWeight = mix(vec3(0.06), vec3(0.92), clamp(viewFresnel.r * 1.35 + (1.0 - NdotV) * 0.28, 0.0, 1.0)) * (1.0 - roughness * 0.65);
  vec3 envWeight = mix(dryEnvWeight, waterEnvWeight, waterOrIce);
  // Attenuate diffuse bed slightly as grazing water/ice reflection takes over for energy conservation
  vec3 baseAmbientBed = ambientIrr * albedo * mix(1.0, clamp(1.0 - waterEnvWeight.r * 0.65, 0.28, 1.0), waterOrIce);
  vec3 ambient = (baseAmbientBed + envReflCol * envWeight) * mix(ao, mix(ao, 1.0, 0.65), waterOrIce);

  // Rim light opposite the sun for 3D silhouette clarity
  vec3 rimL = normalize(vec3(-L.x, 0.45, -L.z));
  float rimNdotL = max(dot(N, rimL), 0.0);
  vec3 rim = albedo * rimCol * rimNdotL * rimAmt * ao * foliageMask;

  vec3 hdr = ambient + direct * directBoost + foliageScatter + rim + snowGlint * (uLightingEnv == 2 ? 0.4 : 1.0);
  vec3 mapped = acesToneMap(hdr);
  vec3 srgb = pow(mapped, vec3(1.0 / 2.2));
  fragColor = vec4(srgb, 1.0);
}
`;

// Displaced quad wireframe overlay shader (hugs active height displacement 1:1)
const WIRE_3D_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 3) in vec2 aUv;

uniform mat4 uViewProj;
uniform sampler2D uHeightMap;
uniform float uRepeat;
uniform float uDispScale;
uniform float uUseTriplanar;
uniform float uTriScale;

void main() {
  vec2 uv = aUv * uRepeat;
  float h;
  if (uUseTriplanar > 0.5) {
    vec3 sn = normalize(aNormal);
    vec3 triW = pow(abs(sn), vec3(10.0));
    triW /= max(0.0001, triW.x + triW.y + triW.z);
    float sx = sn.x >= 0.0 ? 1.0 : -1.0;
    float sy = sn.y >= 0.0 ? 1.0 : -1.0;
    float sz = sn.z >= 0.0 ? 1.0 : -1.0;
    vec2 uvX = vec2(-sx * aPos.z, aPos.y) * uTriScale + 0.5;
    vec2 uvY = vec2(aPos.x, -sy * aPos.z) * uTriScale + 0.5;
    vec2 uvZ = vec2(sz * aPos.x, aPos.y) * uTriScale + 0.5;
    h =
      textureLod(uHeightMap, uvX, 0.0).r * triW.x +
      textureLod(uHeightMap, uvY, 0.0).r * triW.y +
      textureLod(uHeightMap, uvZ, 0.0).r * triW.z;
  } else {
    h = textureLod(uHeightMap, uv, 0.0).r;
  }
  vec3 displaced = aPos + aNormal * ((h - 0.5) * uDispScale + 0.0028);
  gl_Position = uViewProj * vec4(displaced, 1.0);
}
`;

const WIRE_3D_FS = `#version 300 es
precision highp float;
uniform vec4 uWireColor;
out vec4 fragColor;
void main() {
  fragColor = uWireColor;
}
`;

// Minimal flat unlit billboard shader for the orbiting sun position indicator
const SUN_IND_VS = `#version 300 es
precision highp float;

uniform mat4 uViewProj;
uniform vec3 uSunPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform float uSize;

out vec2 vQuad;

void main() {
  vec2 corners[6] = vec2[6](
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2(-1.0,  1.0),
    vec2(-1.0,  1.0),
    vec2( 1.0, -1.0),
    vec2( 1.0,  1.0)
  );
  vec2 q = corners[gl_VertexID];
  vQuad = q;
  vec3 worldPos = uSunPos + (uCamRight * q.x + uCamUp * q.y) * uSize;
  gl_Position = uViewProj * vec4(worldPos, 1.0);
}
`;

const SUN_IND_FS = `#version 300 es
precision highp float;

in vec2 vQuad;
uniform vec3 uSunColor;
out vec4 fragColor;

void main() {
  float r = length(vQuad);
  float aa = max(fwidth(r), 0.03);
  float disc = 1.0 - smoothstep(0.52 - aa, 0.52 + aa, r);
  float ringOuter = 1.0 - smoothstep(0.86 - aa, 0.86 + aa, r);
  float ringInner = smoothstep(0.72 - aa, 0.72 + aa, r);
  float ring = ringOuter * ringInner * 0.78;
  float alpha = clamp(max(disc, ring), 0.0, 1.0);
  if (alpha < 0.01) discard;

  vec3 col = clamp(uSunColor * 1.08, vec3(0.0), vec3(1.0));
  fragColor = vec4(col, alpha);
}
`;

interface MeshBuffers {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  indexCount: number;
  wireVao: WebGLVertexArrayObject;
  wireIbo: WebGLBuffer;
  wireIndexCount: number;
}

interface MeshGeometryData {
  vertices: Float32Array;
  indices: Uint32Array;
  wireIndices: Uint32Array;
}

// Build clean quad wireframe line indices (skipping diagonals & downsampling dense grids slightly for crisp legibility)
function buildGridWireIndices(
  faceCount: number,
  segs: number,
  wireStride = 2
): Uint32Array {
  const cols = segs + 1;
  const vertsPerFace = cols * cols;
  const lines: number[] = [];

  for (let f = 0; f < faceCount; f++) {
    const base = f * vertsPerFace;
    // Horizontal lines along U
    for (let iv = 0; iv <= segs; iv += wireStride) {
      for (let iu = 0; iu < segs; iu++) {
        const a = base + iv * cols + iu;
        lines.push(a, a + 1);
      }
    }
    if (segs % wireStride !== 0) {
      for (let iu = 0; iu < segs; iu++) {
        const a = base + segs * cols + iu;
        lines.push(a, a + 1);
      }
    }
    // Vertical lines along V
    for (let iu = 0; iu <= segs; iu += wireStride) {
      for (let iv = 0; iv < segs; iv++) {
        const a = base + iv * cols + iu;
        lines.push(a, a + cols);
      }
    }
    if (segs % wireStride !== 0) {
      for (let iv = 0; iv < segs; iv++) {
        const a = base + iv * cols + segs;
        lines.push(a, a + cols);
      }
    }
  }

  return new Uint32Array(lines);
}

function terrainHeightFn(x: number, z: number): number {
  const r2 = x * x + z * z;
  const mound = 0.24 * Math.exp(-r2 * 0.55);
  const wave1 = 0.085 * Math.sin(x * 1.9 + 0.4) * Math.cos(z * 1.7 - 0.3);
  const wave2 = 0.045 * Math.cos((x + z) * 2.8);
  const edgeRoll = -0.14 * Math.max(0, r2 - 1.35) * 0.35;
  return mound + wave1 + wave2 + edgeRoll - 0.08;
}

function buildGridGeometry(segs: number, size: number, rolling: boolean): MeshGeometryData {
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

  const wireIndices = buildGridWireIndices(1, segs, 4);
  return { vertices, indices, wireIndices };
}

const CUBE_FACES: Array<{
  n: [number, number, number];
  u: [number, number, number];
  v: [number, number, number];
}> = [
  { n: [1, 0, 0], u: [0, 0, -1], v: [0, 1, 0] },
  { n: [-1, 0, 0], u: [0, 0, 1], v: [0, 1, 0] },
  { n: [0, 1, 0], u: [1, 0, 0], v: [0, 0, -1] },
  { n: [0, -1, 0], u: [1, 0, 0], v: [0, 0, 1] },
  { n: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0] },
  { n: [0, 0, -1], u: [-1, 0, 0], v: [0, 1, 0] },
];

// Equal-area Spherified Cube geometry: uniform triangle density at poles & equator with zero pinching
function buildSphereGeometry(faceSegs: number, radius: number): MeshGeometryData {
  const cols = faceSegs + 1;
  const vertsPerFace = cols * cols;
  const vertices = new Float32Array(CUBE_FACES.length * vertsPerFace * 11);
  const indices = new Uint32Array(CUBE_FACES.length * faceSegs * faceSegs * 6);

  let vi = 0;
  let ii = 0;

  for (let f = 0; f < CUBE_FACES.length; f++) {
    const face = CUBE_FACES[f];
    const baseVert = f * vertsPerFace;

    for (let iv = 0; iv <= faceSegs; iv++) {
      const vf = iv / faceSegs;
      const sv = vf * 2 - 1;
      for (let iu = 0; iu <= faceSegs; iu++) {
        const uf = iu / faceSegs;
        const su = uf * 2 - 1;

        const cx = face.n[0] + su * face.u[0] + sv * face.v[0];
        const cy = face.n[1] + su * face.u[1] + sv * face.v[1];
        const cz = face.n[2] + su * face.u[2] + sv * face.v[2];

        const x2 = cx * cx;
        const y2 = cy * cy;
        const z2 = cz * cz;

        const sx = cx * Math.sqrt(Math.max(0, 1 - y2 * 0.5 - z2 * 0.5 + (y2 * z2) / 3));
        const sy = cy * Math.sqrt(Math.max(0, 1 - z2 * 0.5 - x2 * 0.5 + (z2 * x2) / 3));
        const sz = cz * Math.sqrt(Math.max(0, 1 - x2 * 0.5 - y2 * 0.5 + (x2 * y2) / 3));
        const len = Math.hypot(sx, sy, sz) || 1;
        const nx = sx / len;
        const ny = sy / len;
        const nz = sz / len;

        const dotUN = face.u[0] * nx + face.u[1] * ny + face.u[2] * nz;
        const rtx = face.u[0] - dotUN * nx;
        const rty = face.u[1] - dotUN * ny;
        const rtz = face.u[2] - dotUN * nz;
        const tLen = Math.hypot(rtx, rty, rtz) || 1;

        vertices[vi++] = nx * radius;
        vertices[vi++] = ny * radius;
        vertices[vi++] = nz * radius;
        vertices[vi++] = nx;
        vertices[vi++] = ny;
        vertices[vi++] = nz;
        vertices[vi++] = rtx / tLen;
        vertices[vi++] = rty / tLen;
        vertices[vi++] = rtz / tLen;
        vertices[vi++] = uf;
        vertices[vi++] = vf;
      }
    }

    for (let iv = 0; iv < faceSegs; iv++) {
      for (let iu = 0; iu < faceSegs; iu++) {
        const a = baseVert + iv * cols + iu;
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
  }

  const wireIndices = buildGridWireIndices(CUBE_FACES.length, faceSegs, 3);
  return { vertices, indices, wireIndices };
}

// Watertight bevelled rounded box (used for both Cube and thick architectural Slab)
// Identical smooth outward normals at all shared bevel edges so vertex displacement never cracks
function buildBevelBoxGeometry(
  faceSegs: number,
  hx: number,
  hy: number,
  hz: number,
  bevelRadius: number
): MeshGeometryData {
  const r = Math.min(bevelRadius, hx * 0.45, hy * 0.45, hz * 0.45);
  const ix = Math.max(0.001, hx - r);
  const iy = Math.max(0.001, hy - r);
  const iz = Math.max(0.001, hz - r);

  const cols = faceSegs + 1;
  const vertsPerFace = cols * cols;
  const vertices = new Float32Array(CUBE_FACES.length * vertsPerFace * 11);
  const indices = new Uint32Array(CUBE_FACES.length * faceSegs * faceSegs * 6);

  let vi = 0;
  let ii = 0;

  for (let f = 0; f < CUBE_FACES.length; f++) {
    const face = CUBE_FACES[f];
    const baseVert = f * vertsPerFace;

    for (let iv = 0; iv <= faceSegs; iv++) {
      const vf = iv / faceSegs;
      const sv = vf * 2 - 1;
      for (let iu = 0; iu <= faceSegs; iu++) {
        const uf = iu / faceSegs;
        const su = uf * 2 - 1;

        const cx = face.n[0] + su * face.u[0] + sv * face.v[0];
        const cy = face.n[1] + su * face.u[1] + sv * face.v[1];
        const cz = face.n[2] + su * face.u[2] + sv * face.v[2];

        const px = cx * hx;
        const py = cy * hy;
        const pz = cz * hz;

        const kx = Math.max(-ix, Math.min(ix, px));
        const ky = Math.max(-iy, Math.min(iy, py));
        const kz = Math.max(-iz, Math.min(iz, pz));

        const dx = px - kx;
        const dy = py - ky;
        const dz = pz - kz;
        const d = Math.hypot(dx, dy, dz) || 1;
        const nx = dx / d;
        const ny = dy / d;
        const nz = dz / d;

        const dotUN = face.u[0] * nx + face.u[1] * ny + face.u[2] * nz;
        const rtx = face.u[0] - dotUN * nx;
        const rty = face.u[1] - dotUN * ny;
        const rtz = face.u[2] - dotUN * nz;
        const tLen = Math.hypot(rtx, rty, rtz) || 1;

        vertices[vi++] = kx + nx * r;
        vertices[vi++] = ky + ny * r;
        vertices[vi++] = kz + nz * r;
        vertices[vi++] = nx;
        vertices[vi++] = ny;
        vertices[vi++] = nz;
        vertices[vi++] = rtx / tLen;
        vertices[vi++] = rty / tLen;
        vertices[vi++] = rtz / tLen;
        vertices[vi++] = uf;
        vertices[vi++] = vf;
      }
    }

    for (let iv = 0; iv < faceSegs; iv++) {
      for (let iu = 0; iu < faceSegs; iu++) {
        const a = baseVert + iv * cols + iu;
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
  }

  const wireIndices = buildGridWireIndices(CUBE_FACES.length, faceSegs, 3);
  return { vertices, indices, wireIndices };
}

function hash3D(ix: number, iy: number, iz: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(iz, 2147483647);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

// Smooth C2 3D value noise in [-1, 1] for deterministic organic rock/boulder sculpting
function smoothNoise3D(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;

  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  const uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
  const uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);

  const c000 = hash3D(ix, iy, iz);
  const c100 = hash3D(ix + 1, iy, iz);
  const c010 = hash3D(ix, iy + 1, iz);
  const c110 = hash3D(ix + 1, iy + 1, iz);
  const c001 = hash3D(ix, iy, iz + 1);
  const c101 = hash3D(ix + 1, iy, iz + 1);
  const c011 = hash3D(ix, iy + 1, iz + 1);
  const c111 = hash3D(ix + 1, iy + 1, iz + 1);

  const x00 = c000 + (c100 - c000) * ux;
  const x10 = c010 + (c110 - c010) * ux;
  const x01 = c001 + (c101 - c001) * ux;
  const x11 = c011 + (c111 - c011) * ux;

  const y0 = x00 + (x10 - x00) * uy;
  const y1 = x01 + (x11 - x01) * uy;

  return (y0 + (y1 - y0) * uz) * 2 - 1;
}

function evalBoulderPoint(ux: number, uy: number, uz: number, radius: number): [number, number, number] {
  // Multi-octave asymmetrical boulder lobes, faceted rock planes & organic crags
  const lobe1 = smoothNoise3D(ux * 1.45 + 3.1, uy * 1.45 - 1.8, uz * 1.45 + 2.7);
  const lobe2 = smoothNoise3D(ux * 2.85 - 5.4, uy * 2.85 + 4.2, uz * 2.85 - 3.1);
  const crag = smoothNoise3D(ux * 5.6 + 1.9, uy * 5.6 + 6.7, uz * 5.6 - 5.2);
  const ridge = 1.0 - Math.abs(smoothNoise3D(ux * 2.15 + 7.8, uy * 2.15 - 2.6, uz * 2.15 + 0.9));

  // Asymmetrical mass distribution (natural lopsided boulder silhouette, slightly seated base)
  const asym =
    0.11 * Math.sin(ux * 1.9 + 0.6) * Math.cos(uz * 1.5 - 0.5) +
    0.08 * ux * (uy + 0.25) -
    0.09 * Math.max(0, -uy - 0.18) * Math.max(0, -uy - 0.18);

  const r =
    radius *
    (0.94 + lobe1 * 0.24 + lobe2 * 0.11 + crag * 0.042 + (ridge - 0.52) * 0.14 + asym);

  let x = ux * r * 1.18;
  let y = uy * r * 0.86;
  let z = uz * r * 0.98;

  // Subtle sculptural boulder lean
  x += y * 0.11;
  z -= x * 0.06;

  // Natural large rock chip cleavage plane: slices off the protruding upper-front lobe
  // into an almost-flat chipped stone facet with a crisp bevelled fracture rim
  const cnLen = Math.hypot(0.18, 0.54, 0.822);
  const cnx = 0.18 / cnLen;
  const cny = 0.54 / cnLen;
  const cnz = 0.822 / cnLen;
  const proj = x * cnx + y * cny + z * cnz;

  // Project onto cleavage plane tangent coordinates so micro-fracture relief stays strictly planar
  const pxPlanar = x - cnx * proj;
  const pyPlanar = y - cny * proj;
  const pzPlanar = z - cnz * proj;
  const fracture =
    smoothNoise3D(pxPlanar * 3.8 + 4.2, pyPlanar * 3.8 - 2.1, pzPlanar * 3.8 + 1.5) * 0.018 +
    smoothNoise3D(pxPlanar * 8.4 - 1.3, pyPlanar * 8.4 + 3.7, pzPlanar * 8.4 - 4.4) * 0.006;

  const planeDist = 0.74 + fracture;
  const bevelK = 0.085;
  const h = Math.max(bevelK - Math.abs(proj - planeDist), 0) / bevelK;
  const clipped = Math.min(proj, planeDist) - h * h * h * bevelK * (1 / 6);
  const cut = proj - clipped;
  if (cut > 0) {
    x -= cnx * cut;
    y -= cny * cut;
    z -= cnz * cut;
  }

  return [x, y, z];
}

// Asymmetrical bumpy organic Boulder geometry with exact seamless finite-difference normals
function buildRockGeometry(faceSegs: number, radius: number): MeshGeometryData {
  const cols = faceSegs + 1;
  const vertsPerFace = cols * cols;
  const vertices = new Float32Array(CUBE_FACES.length * vertsPerFace * 11);
  const indices = new Uint32Array(CUBE_FACES.length * faceSegs * faceSegs * 6);
  const eps = 0.0045;

  let vi = 0;
  let ii = 0;

  for (let f = 0; f < CUBE_FACES.length; f++) {
    const face = CUBE_FACES[f];
    const baseVert = f * vertsPerFace;

    for (let iv = 0; iv <= faceSegs; iv++) {
      const vf = iv / faceSegs;
      const sv = vf * 2 - 1;
      for (let iu = 0; iu <= faceSegs; iu++) {
        const uf = iu / faceSegs;
        const su = uf * 2 - 1;

        const cx = face.n[0] + su * face.u[0] + sv * face.v[0];
        const cy = face.n[1] + su * face.u[1] + sv * face.v[1];
        const cz = face.n[2] + su * face.u[2] + sv * face.v[2];

        const x2 = cx * cx;
        const y2 = cy * cy;
        const z2 = cz * cz;

        const sx = cx * Math.sqrt(Math.max(0, 1 - y2 * 0.5 - z2 * 0.5 + (y2 * z2) / 3));
        const sy = cy * Math.sqrt(Math.max(0, 1 - z2 * 0.5 - x2 * 0.5 + (z2 * x2) / 3));
        const sz = cz * Math.sqrt(Math.max(0, 1 - x2 * 0.5 - y2 * 0.5 + (x2 * y2) / 3));
        const sLen = Math.hypot(sx, sy, sz) || 1;
        const ux = sx / sLen;
        const uy = sy / sLen;
        const uz = sz / sLen;

        const [px, py, pz] = evalBoulderPoint(ux, uy, uz, radius);

        // Construct tangent basis on unit sphere for continuous cross-seam normals
        const refX = Math.abs(uy) < 0.9 ? 0 : 1;
        const refY = Math.abs(uy) < 0.9 ? 1 : 0;
        const refZ = 0;
        let t1x = refY * uz - refZ * uy;
        let t1y = refZ * ux - refX * uz;
        let t1z = refX * uy - refY * ux;
        const t1Len = Math.hypot(t1x, t1y, t1z) || 1;
        t1x /= t1Len;
        t1y /= t1Len;
        t1z /= t1Len;

        const t2x = uy * t1z - uz * t1y;
        const t2y = uz * t1x - ux * t1z;
        const t2z = ux * t1y - uy * t1x;

        const stepDir = (ax: number, ay: number, az: number): [number, number, number] => {
          const l = Math.hypot(ax, ay, az) || 1;
          return evalBoulderPoint(ax / l, ay / l, az / l, radius);
        };

        const p1p = stepDir(ux + t1x * eps, uy + t1y * eps, uz + t1z * eps);
        const p1m = stepDir(ux - t1x * eps, uy - t1y * eps, uz - t1z * eps);
        const p2p = stepDir(ux + t2x * eps, uy + t2y * eps, uz + t2z * eps);
        const p2m = stepDir(ux - t2x * eps, uy - t2y * eps, uz - t2z * eps);

        const d1x = p1p[0] - p1m[0];
        const d1y = p1p[1] - p1m[1];
        const d1z = p1p[2] - p1m[2];
        const d2x = p2p[0] - p2m[0];
        const d2y = p2p[1] - p2m[1];
        const d2z = p2p[2] - p2m[2];

        let nx = d1y * d2z - d1z * d2y;
        let ny = d1z * d2x - d1x * d2z;
        let nz = d1x * d2y - d1y * d2x;
        // Ensure outward normal orientation
        if (nx * ux + ny * uy + nz * uz < 0) {
          nx = -nx;
          ny = -ny;
          nz = -nz;
        }
        const nLen = Math.hypot(nx, ny, nz) || 1;
        nx /= nLen;
        ny /= nLen;
        nz /= nLen;

        const dotUN = face.u[0] * nx + face.u[1] * ny + face.u[2] * nz;
        const rtx = face.u[0] - dotUN * nx;
        const rty = face.u[1] - dotUN * ny;
        const rtz = face.u[2] - dotUN * nz;
        const tLen = Math.hypot(rtx, rty, rtz) || 1;

        vertices[vi++] = px;
        vertices[vi++] = py;
        vertices[vi++] = pz;
        vertices[vi++] = nx;
        vertices[vi++] = ny;
        vertices[vi++] = nz;
        vertices[vi++] = rtx / tLen;
        vertices[vi++] = rty / tLen;
        vertices[vi++] = rtz / tLen;
        vertices[vi++] = uf;
        vertices[vi++] = vf;
      }
    }

    for (let iv = 0; iv < faceSegs; iv++) {
      for (let iu = 0; iu < faceSegs; iu++) {
        const a = baseVert + iv * cols + iu;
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
  }

  const wireIndices = buildGridWireIndices(CUBE_FACES.length, faceSegs, 3);
  return { vertices, indices, wireIndices };
}

function createMeshBuffers(
  gl: WebGL2RenderingContext,
  data: MeshGeometryData
): MeshBuffers {
  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  const ibo = gl.createBuffer();
  const wireVao = gl.createVertexArray();
  const wireIbo = gl.createBuffer();
  if (!vao || !vbo || !ibo || !wireVao || !wireIbo) {
    throw new Error('Failed to create 3D buffers');
  }

  const stride = 11 * 4;

  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, data.vertices, gl.STATIC_DRAW);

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

  gl.bindVertexArray(wireVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 3 * 4);
  gl.enableVertexAttribArray(3);
  gl.vertexAttribPointer(3, 2, gl.FLOAT, false, stride, 9 * 4);

  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIbo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.wireIndices, gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  return {
    vao,
    vbo,
    ibo,
    indexCount: data.indices.length,
    wireVao,
    wireIbo,
    wireIndexCount: data.wireIndices.length,
  };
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

function mat4Perspective(
  fovyRad: number,
  aspect: number,
  near: number,
  far: number,
  out = new Float32Array(16)
): Float32Array {
  const f = 1 / Math.tan(fovyRad / 2);
  const nf = 1 / (near - far);
  out.fill(0);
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
  up: [number, number, number],
  out = new Float32Array(16)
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

function mat4Mul(
  a: Float32Array,
  b: Float32Array,
  out = new Float32Array(16)
): Float32Array {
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

const MAX_RELIEF_DISP = 0.18;
const MAX_POM_DEPTH = 0.22;

export const Material3DPreview: React.FC<Material3DPreviewProps> = ({
  maps,
  enabledMaps = ALL_MAPS_ENABLED,
  tile,
  pixelated,
  pixelGridRes,
  sunAngle,
  sunElevation,
  frostSnow = 0,
  animFrames,
  animFrameIndex = 0,
  animActive = false,
  hudOverlaySlot,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const sunEdgeRef = useRef<HTMLDivElement | null>(null);

  const [meshType, setMeshType] = useState<PreviewMeshType>('terrain');
  const [lightingEnv, setLightingEnv] = useState<LightingEnvType>('studio');
  const [showWireframe, setShowWireframe] = useState<boolean>(false);
  const [showHeatmap, setShowHeatmap] = useState<boolean>(false);
  const [repeat, setRepeat] = useState<1 | 2 | 3>(2);
  const [reliefAmount, setReliefAmount] = useState<number>(36);
  const [pomAmount, setPomAmount] = useState<number>(0);
  const [orbitSun, setOrbitSun] = useState<boolean>(false);

  const lastReliefRef = useRef<number>(36);
  const lastPomRef = useRef<number>(45);

  const cameraRef = useRef({
    yaw: 0.58,
    pitch: 0.62,
    distance: 3.15,
    sunOrbitPhase: 0,
  });

  const activeFrameSample =
    animActive && animFrames && animFrames.length > 0 ? animFrames[0] : maps;

  const resolvedVoxelGrid =
    pixelated && activeFrameSample
      ? Math.min(2048, Math.max(16, pixelGridRes ?? activeFrameSample.height.width))
      : 0;

  const stateRef = useRef({
    meshType,
    lightingEnv,
    showWireframe,
    showHeatmap,
    repeat,
    reliefAmount,
    pomAmount,
    orbitSun,
    sunAngle,
    sunElevation,
    frostSnow,
    voxelGrid: resolvedVoxelGrid,
    animActive,
    animFrameIndex,
    enabledMaps,
  });
  stateRef.current = {
    meshType,
    lightingEnv,
    showWireframe,
    showHeatmap,
    repeat,
    reliefAmount,
    pomAmount,
    orbitSun,
    sunAngle,
    sunElevation,
    frostSnow,
    voxelGrid: resolvedVoxelGrid,
    animActive,
    animFrameIndex,
    enabledMaps,
  };

  const [contextVersion, setContextVersion] = useState(0);
  const samplerRef = useRef({ tile, pixelated });
  samplerRef.current = { tile, pixelated };

  type PbrTexSet = Record<'albedo' | 'normal' | 'height' | 'roughness' | 'ao', WebGLTexture>;

  const glStateRef = useRef<{
    gl: WebGL2RenderingContext;
    prog: WebGLProgram;
    wireProg: WebGLProgram;
    sunProg: WebGLProgram;
    emptyVao: WebGLVertexArrayObject;
    meshes: Record<PreviewMeshType, MeshBuffers>;
    textures: PbrTexSet;
    animFrameTextures: PbrTexSet[];
    hasMaps: boolean;
    needsRedraw: boolean;
    scheduleRender: () => void;
  } | null>(null);

  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const dragRef = useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);
  const pinchRef = useRef<{ dist: number; distance: number } | null>(null);

  const requestRedraw = () => {
    const st = glStateRef.current;
    if (st) {
      st.needsRedraw = true;
      st.scheduleRender();
    }
  };

  // Initialize WebGL2 3D PBR renderer with on-demand RAF and context loss recovery
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const gl =
      canvas.getContext('webgl2', {
        antialias: true,
        alpha: false,
        powerPreference: 'high-performance',
      }) ||
      canvas.getContext('webgl2', {
        antialias: true,
        alpha: false,
      }) ||
      canvas.getContext('webgl2');
    if (!gl) return;

    let prog: WebGLProgram;
    let wireProg: WebGLProgram;
    let sunProg: WebGLProgram;
    let emptyVao: WebGLVertexArrayObject | null;
    let meshes: Record<PreviewMeshType, MeshBuffers>;
    try {
      prog = compileProgram(gl, PBR_3D_VS, PBR_3D_FS);
      wireProg = compileProgram(gl, WIRE_3D_VS, WIRE_3D_FS);
      sunProg = compileProgram(gl, SUN_IND_VS, SUN_IND_FS);
      emptyVao = gl.createVertexArray();
      if (!emptyVao) throw new Error('Failed to create sun indicator VAO');
      meshes = {
        terrain: createMeshBuffers(gl, buildGridGeometry(112, 2.75, true)),
        sphere: createMeshBuffers(gl, buildSphereGeometry(44, 1.05)),
        plane: createMeshBuffers(gl, buildGridGeometry(112, 2.55, false)),
        cube: createMeshBuffers(gl, buildBevelBoxGeometry(36, 0.86, 0.86, 0.86, 0.13)),
        slab: createMeshBuffers(gl, buildBevelBoxGeometry(36, 1.42, 0.92, 0.34, 0.075)),
        rock: createMeshBuffers(gl, buildRockGeometry(48, 0.98)),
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

    let rafId = 0;
    let disposed = false;
    let lastTime = performance.now();
    const projMat = new Float32Array(16);
    const viewMat = new Float32Array(16);
    const viewProjMat = new Float32Array(16);

    const scheduleRender = () => {
      if (disposed || rafId !== 0) return;
      lastTime = performance.now();
      rafId = requestAnimationFrame(renderLoop);
    };

    glStateRef.current = {
      gl,
      prog,
      wireProg,
      sunProg,
      emptyVao,
      meshes,
      textures,
      animFrameTextures: [],
      hasMaps: false,
      needsRedraw: true,
      scheduleRender,
    };

    const onContextLost = (e: Event) => {
      e.preventDefault();
      if (rafId !== 0) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };
    const onContextRestored = () => {
      setContextVersion((v) => v + 1);
    };
    canvas.addEventListener('webglcontextlost', onContextLost, false);
    canvas.addEventListener('webglcontextrestored', onContextRestored, false);

    const uViewProj = gl.getUniformLocation(prog, 'uViewProj');
    const uHeightMap = gl.getUniformLocation(prog, 'uHeightMap');
    const uRepeat = gl.getUniformLocation(prog, 'uRepeat');
    const uDispScale = gl.getUniformLocation(prog, 'uDispScale');
    const uUseTriplanar = gl.getUniformLocation(prog, 'uUseTriplanar');
    const uTriScale = gl.getUniformLocation(prog, 'uTriScale');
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
    const uFrostSnow = gl.getUniformLocation(prog, 'uFrostSnow');
    const uLightingEnv = gl.getUniformLocation(prog, 'uLightingEnv');
    const uShowHeatmap = gl.getUniformLocation(prog, 'uShowHeatmap');
    const uEnableAlbedo = gl.getUniformLocation(prog, 'uEnableAlbedo');
    const uEnableNormal = gl.getUniformLocation(prog, 'uEnableNormal');
    const uEnableRoughness = gl.getUniformLocation(prog, 'uEnableRoughness');
    const uEnableAo = gl.getUniformLocation(prog, 'uEnableAo');

    const uWireViewProj = gl.getUniformLocation(wireProg, 'uViewProj');
    const uWireHeightMap = gl.getUniformLocation(wireProg, 'uHeightMap');
    const uWireRepeat = gl.getUniformLocation(wireProg, 'uRepeat');
    const uWireDispScale = gl.getUniformLocation(wireProg, 'uDispScale');
    const uWireUseTriplanar = gl.getUniformLocation(wireProg, 'uUseTriplanar');
    const uWireTriScale = gl.getUniformLocation(wireProg, 'uTriScale');
    const uWireColor = gl.getUniformLocation(wireProg, 'uWireColor');

    const uSunViewProj = gl.getUniformLocation(sunProg, 'uViewProj');
    const uSunIndPos = gl.getUniformLocation(sunProg, 'uSunPos');
    const uSunCamRight = gl.getUniformLocation(sunProg, 'uCamRight');
    const uSunCamUp = gl.getUniformLocation(sunProg, 'uCamUp');
    const uSunIndSize = gl.getUniformLocation(sunProg, 'uSize');
    const uSunIndColor = gl.getUniformLocation(sunProg, 'uSunColor');

    const ENV_INDEX: Record<LightingEnvType, number> = {
      studio: 0,
      golden: 1,
      overcast: 2,
      night: 3,
    };

    const ENV_CLEAR: Record<LightingEnvType, [number, number, number]> = {
      studio: [0.038, 0.052, 0.044],
      golden: [0.072, 0.048, 0.038],
      overcast: [0.052, 0.064, 0.072],
      night: [0.020, 0.030, 0.058],
    };

    const renderLoop = (now: number) => {
      rafId = 0;
      if (disposed) return;
      const st = glStateRef.current;
      if (!st || !st.hasMaps || gl.isContextLost()) return;

      const dt = Math.min(0.05, Math.max(0, (now - lastTime) / 1000));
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
      const [bgR, bgG, bgB] = ENV_CLEAR[cfg.lightingEnv];
      gl.clearColor(bgR, bgG, bgB, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      const cam = cameraRef.current;
      const cosPitch = Math.cos(cam.pitch);
      const eye: [number, number, number] = [
        Math.sin(cam.yaw) * cosPitch * cam.distance,
        Math.sin(cam.pitch) * cam.distance,
        Math.cos(cam.yaw) * cosPitch * cam.distance,
      ];
      const proj = mat4Perspective((42 * Math.PI) / 180, w / Math.max(1, h), 0.1, 40.0, projMat);
      const view = mat4LookAt(
        eye,
        [0, cfg.meshType === 'terrain' ? 0.05 : 0, 0],
        [0, 1, 0],
        viewMat
      );
      const viewProj = mat4Mul(proj, view, viewProjMat);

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

      const reliefNorm = Math.min(1, Math.max(0, cfg.reliefAmount / 100));
      const pomNorm = Math.min(1, Math.max(0, cfg.pomAmount / 100));
      const heightOn = cfg.enabledMaps.height;
      const effectiveDisp = heightOn ? reliefNorm * MAX_RELIEF_DISP : 0.0;
      const normalStrength = 0.55 + reliefNorm * 1.15;
      const useTriplanar =
        cfg.meshType === 'sphere' ||
        cfg.meshType === 'cube' ||
        cfg.meshType === 'slab' ||
        cfg.meshType === 'rock';
      const triBaseFactor =
        cfg.meshType === 'cube'
          ? 0.58
          : cfg.meshType === 'slab'
            ? 0.54
            : cfg.meshType === 'rock'
              ? 0.50
              : 0.48;
      const triScale = cfg.repeat * triBaseFactor;
      const mesh = st.meshes[cfg.meshType];
      // Scale POM depth naturally with UV tiling so real-world surface depth stays consistent at 1x/2x/3x
      const effectivePomDepth = heightOn ? pomNorm * MAX_POM_DEPTH * (cfg.repeat / 2.0) : 0.0;

      gl.useProgram(prog);
      gl.uniformMatrix4fv(uViewProj, false, viewProj);
      gl.uniform1f(uRepeat, cfg.repeat);
      gl.uniform1f(uDispScale, effectiveDisp);
      gl.uniform1f(uUseTriplanar, useTriplanar ? 1.0 : 0.0);
      gl.uniform1f(uTriScale, triScale);
      gl.uniform3f(uCamPos, eye[0], eye[1], eye[2]);
      gl.uniform3f(uSunDir, sunX, sunY, sunZ);
      gl.uniform3f(uSunColor, sunR, sunG, sunB);
      gl.uniform1f(uNormalStrength, normalStrength);
      gl.uniform1f(uPomDepth, effectivePomDepth);
      gl.uniform1f(uVoxelGrid, cfg.voxelGrid);
      gl.uniform1f(uFrostSnow, cfg.frostSnow);
      gl.uniform1i(uLightingEnv, ENV_INDEX[cfg.lightingEnv]);
      gl.uniform1f(uShowHeatmap, cfg.showHeatmap ? 1.0 : 0.0);
      gl.uniform1f(uEnableAlbedo, cfg.enabledMaps.albedo ? 1.0 : 0.0);
      gl.uniform1f(uEnableNormal, cfg.enabledMaps.normal ? 1.0 : 0.0);
      gl.uniform1f(uEnableRoughness, cfg.enabledMaps.roughness ? 1.0 : 0.0);
      gl.uniform1f(uEnableAo, cfg.enabledMaps.ao ? 1.0 : 0.0);

      const useAnimTex = cfg.animActive && st.animFrameTextures.length > 0;
      const frameCount = st.animFrameTextures.length;
      const frameIdx = useAnimTex
        ? ((Math.floor(cfg.animFrameIndex) % frameCount) + frameCount) % frameCount
        : 0;
      const activeTextures = useAnimTex ? st.animFrameTextures[frameIdx] : st.textures;

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, activeTextures.albedo);
      gl.uniform1i(uAlbedoMap, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, activeTextures.normal);
      gl.uniform1i(uNormalMap, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, activeTextures.height);
      gl.uniform1i(uHeightMap, 2);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, activeTextures.roughness);
      gl.uniform1i(uRoughnessMap, 3);

      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, activeTextures.ao);
      gl.uniform1i(uAoMap, 4);

      if (cfg.showWireframe) {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1.0, 1.0);
      }

      gl.bindVertexArray(mesh.vao);
      gl.drawElements(gl.TRIANGLES, mesh.indexCount, gl.UNSIGNED_INT, 0);
      gl.bindVertexArray(null);

      if (cfg.showWireframe) {
        gl.disable(gl.POLYGON_OFFSET_FILL);
        gl.useProgram(wireProg);
        gl.uniformMatrix4fv(uWireViewProj, false, viewProj);
        gl.uniform1i(uWireHeightMap, 2);
        gl.uniform1f(uWireRepeat, cfg.repeat);
        gl.uniform1f(uWireDispScale, effectiveDisp);
        gl.uniform1f(uWireUseTriplanar, useTriplanar ? 1.0 : 0.0);
        gl.uniform1f(uWireTriScale, triScale);
        if (cfg.showHeatmap) {
          gl.uniform4f(uWireColor, 0.05, 0.08, 0.12, 0.55);
        } else {
          gl.uniform4f(uWireColor, 0.58, 0.90, 0.54, 0.44);
        }
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.bindVertexArray(mesh.wireVao);
        gl.drawElements(gl.LINES, mesh.wireIndexCount, gl.UNSIGNED_INT, 0);
        gl.bindVertexArray(null);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }

      // Flat simple orbiting sun indicator (3D depth-tested billboard + edge fallback when off-screen)
      const edgeEl = sunEdgeRef.current;
      if (cfg.orbitSun) {
        const sunOrbitRadius = cfg.meshType === 'slab' ? 1.92 : useTriplanar ? 1.62 : 1.78;
        const sx = sunX * sunOrbitRadius;
        const sy = sunY * sunOrbitRadius;
        const sz = sunZ * sunOrbitRadius;

        gl.useProgram(sunProg);
        gl.uniformMatrix4fv(uSunViewProj, false, viewProj);
        gl.uniform3f(uSunIndPos, sx, sy, sz);
        gl.uniform3f(uSunCamRight, view[0], view[4], view[8]);
        gl.uniform3f(uSunCamUp, view[1], view[5], view[9]);
        gl.uniform1f(uSunIndSize, 0.105);
        gl.uniform3f(uSunIndColor, sunR, sunG, sunB);

        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.bindVertexArray(st.emptyVao);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.bindVertexArray(null);
        gl.depthMask(true);
        gl.disable(gl.BLEND);

        if (edgeEl) {
          const cx = viewProj[0] * sx + viewProj[4] * sy + viewProj[8] * sz + viewProj[12];
          const cy = viewProj[1] * sx + viewProj[5] * sy + viewProj[9] * sz + viewProj[13];
          const cw = viewProj[3] * sx + viewProj[7] * sy + viewProj[11] * sz + viewProj[15];
          const invW = Math.abs(cw) > 1e-4 ? 1 / cw : 1e4;
          const ndcX = cx * invW;
          const ndcY = cy * invW;
          const inView = cw > 0 && Math.abs(ndcX) <= 0.93 && Math.abs(ndcY) <= 0.89;

          if (inView) {
            edgeEl.style.opacity = '0';
          } else {
            let dirX = cw >= 0 ? ndcX : -ndcX;
            let dirY = cw >= 0 ? ndcY : -ndcY;
            const maxX = 0.91;
            const maxY = 0.85;
            const scale = Math.max(Math.abs(dirX) / maxX, Math.abs(dirY) / maxY, 1);
            dirX /= scale;
            dirY /= scale;
            edgeEl.style.left = `${(dirX * 0.5 + 0.5) * 100}%`;
            edgeEl.style.top = `${(0.5 - dirY * 0.5) * 100}%`;
            edgeEl.style.opacity = '0.9';
          }
        }
      } else if (edgeEl) {
        edgeEl.style.opacity = '0';
      }
      if (cfg.orbitSun || st.needsRedraw) {
        rafId = requestAnimationFrame(renderLoop);
      }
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
      if (glStateRef.current) {
        glStateRef.current.needsRedraw = true;
        glStateRef.current.scheduleRender();
      }
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);
    scheduleRender();

    return () => {
      disposed = true;
      if (rafId !== 0) cancelAnimationFrame(rafId);
      ro.disconnect();
      canvas.removeEventListener('webglcontextlost', onContextLost, false);
      canvas.removeEventListener('webglcontextrestored', onContextRestored, false);
      const st = glStateRef.current;
      if (st) {
        if (!gl.isContextLost()) {
          for (const m of Object.values(st.meshes)) {
            gl.deleteVertexArray(m.vao);
            gl.deleteVertexArray(m.wireVao);
            gl.deleteBuffer(m.vbo);
            gl.deleteBuffer(m.ibo);
            gl.deleteBuffer(m.wireIbo);
          }
          for (const t of Object.values(st.textures)) {
            gl.deleteTexture(t);
          }
          for (const set of st.animFrameTextures) {
            for (const t of Object.values(set)) {
              gl.deleteTexture(t);
            }
          }
          gl.deleteVertexArray(st.emptyVao);
          gl.deleteProgram(st.sunProg);
          gl.deleteProgram(st.wireProg);
          gl.deleteProgram(st.prog);
        }
        glStateRef.current = null;
      }
    };
  }, [contextVersion]);

  // Free the GPU context on unmount instead of waiting for garbage collection. Browsers cap live
  // contexts, and going over the cap kills the oldest one: the generator's own canvas.
  useEffect(() => {
    const canvas = canvasRef.current;
    return () => {
      canvas?.getContext('webgl2')?.getExtension('WEBGL_lose_context')?.loseContext();
    };
  }, []);

  // Upload updated static PBR texture maps whenever the generator updates
  useEffect(() => {
    const st = glStateRef.current;
    if (!st || !maps || st.gl.isContextLost()) return;
    const { gl, textures } = st;
    const { tile: curTile, pixelated: curPixelated } = samplerRef.current;

    const maxTex = (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) || 4096;
    const wrapMode = curTile ? gl.REPEAT : gl.MIRRORED_REPEAT;
    const minFilter = gl.LINEAR_MIPMAP_LINEAR;
    const magFilter = curPixelated ? gl.NEAREST : gl.LINEAR;

    const prepareSource = (source: HTMLCanvasElement): HTMLCanvasElement => {
      if (source.width <= maxTex && source.height <= maxTex) return source;
      const tmp = document.createElement('canvas');
      tmp.width = Math.min(source.width, maxTex);
      tmp.height = Math.min(source.height, maxTex);
      const ctx = tmp.getContext('2d', { alpha: false });
      if (ctx) {
        ctx.imageSmoothingEnabled = !curPixelated;
        ctx.drawImage(source, 0, 0, tmp.width, tmp.height);
      }
      return tmp;
    };

    const upload = (tex: WebGLTexture, source: HTMLCanvasElement) => {
      if (source.width === 0 || source.height === 0) return;
      const safeSrc = prepareSource(source);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, safeSrc);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);
      gl.generateMipmap(gl.TEXTURE_2D);
      if (safeSrc !== source) {
        safeSrc.width = 0;
        safeSrc.height = 0;
      }
    };

    upload(textures.albedo, maps.albedo);
    upload(textures.normal, maps.normal);
    upload(textures.height, maps.height);
    upload(textures.roughness, maps.roughness);
    upload(textures.ao, maps.ao);

    st.hasMaps = true;
    st.needsRedraw = true;
    st.scheduleRender();
  }, [maps, contextVersion]);

  // Upload pre-baked 5-map PBR animation loop frames ONCE into WebGL2 textures for zero-stutter 60fps 3D playback
  useEffect(() => {
    const st = glStateRef.current;
    if (!st) return;
    const { gl } = st;

    // Dispose any previous animated frame textures
    if (st.animFrameTextures.length > 0 && !gl.isContextLost()) {
      for (const set of st.animFrameTextures) {
        for (const t of Object.values(set)) {
          gl.deleteTexture(t);
        }
      }
    }
    st.animFrameTextures = [];

    if (!animFrames || animFrames.length === 0 || gl.isContextLost()) {
      st.needsRedraw = true;
      st.scheduleRender();
      return;
    }

    const { tile: curTile, pixelated: curPixelated } = samplerRef.current;
    const maxTex = (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) || 4096;
    const wrapMode = curTile ? gl.REPEAT : gl.MIRRORED_REPEAT;
    const minFilter = gl.LINEAR_MIPMAP_LINEAR;
    const magFilter = curPixelated ? gl.NEAREST : gl.LINEAR;

    const createUploadedTex = (source: HTMLCanvasElement): WebGLTexture => {
      let safeSrc = source;
      if (source.width > maxTex || source.height > maxTex) {
        const tmp = document.createElement('canvas');
        tmp.width = Math.min(source.width, maxTex);
        tmp.height = Math.min(source.height, maxTex);
        const ctx = tmp.getContext('2d', { alpha: false });
        if (ctx) {
          ctx.imageSmoothingEnabled = !curPixelated;
          ctx.drawImage(source, 0, 0, tmp.width, tmp.height);
        }
        safeSrc = tmp;
      }

      const tex = gl.createTexture();
      if (!tex) throw new Error('3D anim texture alloc failed');
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, safeSrc);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, minFilter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);
      gl.generateMipmap(gl.TEXTURE_2D);
      if (safeSrc !== source) {
        safeSrc.width = 0;
        safeSrc.height = 0;
      }
      if (gl.getError() === gl.OUT_OF_MEMORY) {
        gl.deleteTexture(tex);
        throw new Error('GPU VRAM exhausted uploading 3D animation textures');
      }
      return tex;
    };

    const uploaded: PbrTexSet[] = [];
    try {
      while (gl.getError() !== gl.NO_ERROR) {
        // drain
      }
      for (const frame of animFrames) {
        uploaded.push({
          albedo: createUploadedTex(frame.albedo),
          normal: createUploadedTex(frame.normal),
          height: createUploadedTex(frame.height),
          roughness: createUploadedTex(frame.roughness),
          ao: createUploadedTex(frame.ao),
        });
      }
      st.animFrameTextures = uploaded;
      st.hasMaps = true;
      st.needsRedraw = true;
      st.scheduleRender();
    } catch {
      for (const set of uploaded) {
        for (const t of Object.values(set)) {
          if (!gl.isContextLost()) gl.deleteTexture(t);
        }
      }
      st.animFrameTextures = [];
    }
  }, [animFrames, contextVersion]);

  // Fast sampler-only update when tile wrap or pixelated mode changes (zero texture re-upload!)
  useEffect(() => {
    const st = glStateRef.current;
    if (!st || st.gl.isContextLost()) return;
    const { gl } = st;
    const wrapMode = tile ? gl.REPEAT : gl.MIRRORED_REPEAT;
    const magFilter = pixelated ? gl.NEAREST : gl.LINEAR;

    const applyParams = (set: PbrTexSet) => {
      for (const t of Object.values(set)) {
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);
      }
    };

    applyParams(st.textures);
    for (const set of st.animFrameTextures) {
      applyParams(set);
    }
    st.needsRedraw = true;
    st.scheduleRender();
  }, [tile, pixelated, contextVersion]);

  useEffect(() => {
    const isFlatSheet = meshType === 'terrain' || meshType === 'plane';
    if (isFlatSheet) {
      cameraRef.current.pitch = Math.min(1.48, Math.max(0.12, cameraRef.current.pitch));
    }
    requestRedraw();
  }, [
    meshType,
    lightingEnv,
    showWireframe,
    showHeatmap,
    repeat,
    reliefAmount,
    pomAmount,
    orbitSun,
    sunAngle,
    sunElevation,
    frostSnow,
    resolvedVoxelGrid,
    animActive,
    animFrameIndex,
    enabledMaps,
  ]);

  // Wheel zoom
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const cam = cameraRef.current;
      cam.distance = Math.min(5.8, Math.max(1.65, cam.distance * Math.exp(e.deltaY * 0.0014)));
      requestRedraw();
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest('button, input, [data-hud-interactive]')) return;
    e.stopPropagation();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic/detached pointer capture errors
    }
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
        Math.max(1.65, pinchRef.current.distance * (pinchRef.current.dist / curDist))
      );
      requestRedraw();
    } else if (pointersRef.current.size === 1 && dragRef.current) {
      const dx = e.clientX - dragRef.current.x;
      const dy = e.clientY - dragRef.current.y;
      const m = stateRef.current.meshType;
      const isFreeOrbit = m === 'sphere' || m === 'cube' || m === 'slab' || m === 'rock';
      const minPitch = isFreeOrbit ? -1.52 : 0.12;
      const maxPitch = isFreeOrbit ? 1.52 : 1.48;
      cameraRef.current.yaw = dragRef.current.yaw - dx * 0.008;
      cameraRef.current.pitch = Math.min(
        maxPitch,
        Math.max(minPitch, dragRef.current.pitch + dy * 0.007)
      );
      requestRedraw();
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size === 1) {
      const remaining = Array.from(pointersRef.current.values())[0];
      dragRef.current = {
        x: remaining.x,
        y: remaining.y,
        yaw: cameraRef.current.yaw,
        pitch: cameraRef.current.pitch,
      };
      pinchRef.current = null;
    } else if (pointersRef.current.size === 0) {
      dragRef.current = null;
      pinchRef.current = null;
    }
  };

  const resetCamera = () => {
    cameraRef.current.yaw = 0.58;
    cameraRef.current.pitch = meshType === 'slab' ? 0.24 : 0.58;
    cameraRef.current.distance = meshType === 'slab' ? 3.55 : 3.15;
    requestRedraw();
  };

  const selectMesh = (next: PreviewMeshType) => {
    setMeshType(next);
    if (next === 'slab' && cameraRef.current.distance < 3.4) {
      cameraRef.current.distance = 3.55;
      cameraRef.current.pitch = Math.min(cameraRef.current.pitch, 0.34);
    }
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
        if ((e.target as HTMLElement).closest('button, input, [data-hud-interactive]')) return;
        resetCamera();
      }}
      className="absolute inset-0 z-10 cursor-grab touch-none select-none overflow-hidden bg-[#0a0e0b] active:cursor-grabbing"
    >
      <canvas ref={canvasRef} className="block h-full w-full" />

      {/* Flat edge-clamped sun direction marker when Orbit Sun moves outside the viewport frame */}
      <div
        ref={sunEdgeRef}
        aria-hidden="true"
        className="pointer-events-none absolute z-15 flex h-4 w-4 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-[#f2d084]/80 opacity-0 transition-opacity duration-150"
      >
        <span className="h-1.5 w-1.5 rounded-full bg-[#f5d58e]" />
      </div>

      {/* Bottom Interactive 3D Material Studio HUD (+ optional Animation Transport bar stacked cleanly above) */}
      <div className="pointer-events-none absolute inset-x-0 bottom-3 z-20 flex flex-col items-center gap-1.5 px-2 sm:bottom-3.5 sm:px-3">
        {hudOverlaySlot && (
          <div data-hud-interactive="true" className="pointer-events-auto flex max-w-full justify-center">
            {hudOverlaySlot}
          </div>
        )}

        {/* Row 1: Geometry Meshes, Lighting Environments & Inspection Overlays */}
        <div
          data-hud-interactive="true"
          className="no-scrollbar pointer-events-auto flex max-w-full flex-nowrap items-center gap-1 overflow-x-auto rounded-[9px] border border-[#223028] bg-[#0e1411]/90 p-1 shadow-[0_10px_28px_rgba(0,0,0,0.6)] backdrop-blur-md sm:flex-wrap sm:justify-center"
        >
          {/* Mesh Switcher */}
          <div className="inline-flex items-center gap-0.5 rounded-[6px] bg-[#090d0b] p-0.5">
            {(
              [
                { id: 'terrain', label: 'Terrain', icon: Mountain },
                { id: 'sphere', label: 'Sphere', icon: Globe },
                { id: 'plane', label: 'Plane', icon: Square },
                { id: 'cube', label: 'Cube', icon: Box },
                { id: 'slab', label: 'Slab', icon: RectangleHorizontal },
                { id: 'rock', label: 'Rock', icon: Hexagon },
              ] as const
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => selectMesh(id)}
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

          <div className="mx-0.5 h-4 w-px shrink-0 bg-[#223028]" />

          {/* Lighting Environment Switcher */}
          <div
            className="inline-flex items-center gap-0.5 rounded-[6px] bg-[#090d0b] p-0.5"
            title="Switch 3D lighting environment"
          >
            {(
              [
                { id: 'studio', label: 'Studio', icon: Sparkles },
                { id: 'golden', label: 'Golden', icon: Sunrise },
                { id: 'overcast', label: 'Overcast', icon: Cloud },
                { id: 'night', label: 'Night', icon: Moon },
              ] as const
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setLightingEnv(id)}
                className={[
                  btnBase,
                  lightingEnv === id
                    ? 'bg-[#66b858]/20 text-[#8fe082]'
                    : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
                ].join(' ')}
              >
                <Icon className="h-3 w-3" />
                <span>{label}</span>
              </button>
            ))}
          </div>

          <div className="mx-0.5 h-4 w-px shrink-0 bg-[#223028]" />

          {/* Inspection Overlays */}
          <div className="inline-flex items-center gap-0.5 rounded-[6px] bg-[#090d0b] p-0.5">
            <button
              type="button"
              onClick={() => setShowWireframe((v) => !v)}
              className={[
                btnBase,
                showWireframe
                  ? 'bg-[#66b858]/22 text-[#92e084]'
                  : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
              ].join(' ')}
              title="Toggle displaced mesh wireframe overlay"
            >
              <Grid3x3 className="h-3 w-3" />
              <span>Wire</span>
            </button>
            <button
              type="button"
              onClick={() => setShowHeatmap((v) => !v)}
              className={[
                btnBase,
                showHeatmap
                  ? 'bg-[#d4a858]/22 text-[#f0cb7e]'
                  : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
              ].join(' ')}
              title="Toggle topographic elevation height heatmap overlay"
            >
              <Thermometer className="h-3 w-3" />
              <span>Height</span>
            </button>
          </div>
        </div>

        {/* Row 2: Tiling, Relief, POM, Orbit Sun & Reset */}
        <div
          data-hud-interactive="true"
          className="no-scrollbar pointer-events-auto flex max-w-full flex-nowrap items-center gap-1 overflow-x-auto rounded-[9px] border border-[#223028] bg-[#0e1411]/90 p-1 shadow-[0_12px_32px_rgba(0,0,0,0.65)] backdrop-blur-md sm:flex-wrap sm:justify-center"
        >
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

          {/* Continuous 3D Relief (Vertex Displacement + Normal Strength) Slider */}
          <div
            className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#1f2b24] bg-[#131917] px-2 py-1"
            title="Adjust 3D mesh displacement and normal relief strength"
          >
            <button
              type="button"
              onClick={() => {
                if (reliefAmount > 0) {
                  lastReliefRef.current = reliefAmount;
                  setReliefAmount(0);
                } else {
                  setReliefAmount(lastReliefRef.current || 36);
                }
              }}
              className="cursor-pointer text-[11px] font-medium text-[#b5c6bb] transition hover:text-[#e3ebe5]"
              title="Click to toggle Relief on/off"
            >
              Relief
            </button>
            <input
              type="range"
              min={0}
              max={100}
              step={1}
              value={reliefAmount}
              aria-label="3D Relief Amount"
              onChange={(e) => {
                const v = Number(e.target.value);
                if (v > 0) lastReliefRef.current = v;
                setReliefAmount(v);
              }}
              className="studio-range !w-14 sm:!w-16"
            />
            <span className="w-7 text-right font-mono text-[10px] tabular-nums text-[#82d474]">
              {reliefAmount}%
            </span>
          </div>

          {/* Continuous Parallax Occlusion Mapping (POM) Depth Slider */}
          <div
            className={[
              'inline-flex items-center gap-1.5 rounded-[6px] border px-2 py-1 transition',
              pomAmount > 0
                ? 'border-[#66b858]/50 bg-[#66b858]/14'
                : 'border-[#1f2b24] bg-[#131917]',
            ].join(' ')}
            title="Adjust Parallax Occlusion Mapping depth and micro self-shadowing (uses the Height map)"
          >
            <button
              type="button"
              onClick={() => {
                if (pomAmount > 0) {
                  lastPomRef.current = pomAmount;
                  setPomAmount(0);
                } else {
                  setPomAmount(lastPomRef.current || 45);
                }
              }}
              className={[
                'inline-flex cursor-pointer items-center gap-1 text-[11px] font-medium transition',
                pomAmount > 0 ? 'text-[#92e084]' : 'text-[#9cb0a3] hover:text-[#e3ebe5]',
              ].join(' ')}
              title="Click to toggle POM on/off"
            >
              <Layers className="h-3 w-3" />
              <span>POM</span>
            </button>
            <input
              type="range"
              min={0}
              max={100}
              step={1}
              value={pomAmount}
              aria-label="POM Depth"
              onChange={(e) => {
                const v = Number(e.target.value);
                if (v > 0) lastPomRef.current = v;
                setPomAmount(v);
              }}
              className="studio-range !w-14 sm:!w-16"
            />
            <span
              className={[
                'w-7 text-right font-mono text-[10px] tabular-nums',
                pomAmount > 0 ? 'text-[#92e084]' : 'text-[#7f9185]',
              ].join(' ')}
            >
              {pomAmount === 0 ? 'Off' : `${pomAmount}%`}
            </span>
          </div>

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
            title="Orbit sun light around material with a live sun position indicator"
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
