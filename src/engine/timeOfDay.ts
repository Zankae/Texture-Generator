import type { GrassParams } from './schema';

export type TimeOfDayControlledKey =
  | 'sunAngle'
  | 'sunElevation'
  | 'shadowOpacity'
  | 'shadowLength'
  | 'rootAO'
  | 'tipSpecular'
  | 'terrainShadow'
  | 'soilBrightness'
  | 'hueShift'
  | 'saturation'
  | 'brightness'
  | 'tipClamp';

export const TIME_OF_DAY_CONTROLLED_KEYS: TimeOfDayControlledKey[] = [
  'sunAngle',
  'sunElevation',
  'shadowOpacity',
  'shadowLength',
  'rootAO',
  'tipSpecular',
  'terrainShadow',
  'soilBrightness',
  'hueShift',
  'saturation',
  'brightness',
  'tipClamp',
];

interface TimeKeyframe {
  hour: number;
  sunElevation: number;
  shadowOpacity: number;
  shadowLength: number;
  rootAO: number;
  tipSpecular: number;
  terrainShadow: number;
  soilBrightness: number;
  hueShift: number;
  saturation: number;
  brightness: number;
  tipClamp: number;
}

const KEYFRAMES: TimeKeyframe[] = [
  {
    // 00:00 Midnight (cool moonlit night)
    hour: 0.0,
    sunElevation: 42,
    shadowOpacity: 34,
    shadowLength: 1.25,
    rootAO: 84,
    tipSpecular: 12,
    terrainShadow: 56,
    soilBrightness: 10,
    hueShift: 24,
    saturation: 52,
    brightness: 42,
    tipClamp: 10,
  },
  {
    // 03:00 Deep Night
    hour: 3.0,
    sunElevation: 34,
    shadowOpacity: 30,
    shadowLength: 1.45,
    rootAO: 86,
    tipSpecular: 14,
    terrainShadow: 58,
    soilBrightness: 9,
    hueShift: 26,
    saturation: 48,
    brightness: 38,
    tipClamp: 8,
  },
  {
    // 05:00 Pre-Dawn / Blue Hour
    hour: 5.0,
    sunElevation: 18,
    shadowOpacity: 24,
    shadowLength: 1.95,
    rootAO: 78,
    tipSpecular: 22,
    terrainShadow: 48,
    soilBrightness: 14,
    hueShift: 18,
    saturation: 72,
    brightness: 60,
    tipClamp: 18,
  },
  {
    // 06:00 Sunrise
    hour: 6.0,
    sunElevation: 15,
    shadowOpacity: 62,
    shadowLength: 2.4,
    rootAO: 68,
    tipSpecular: 36,
    terrainShadow: 82,
    soilBrightness: 20,
    hueShift: -14,
    saturation: 114,
    brightness: 88,
    tipClamp: 48,
  },
  {
    // 07:30 Golden Morning
    hour: 7.5,
    sunElevation: 28,
    shadowOpacity: 66,
    shadowLength: 1.7,
    rootAO: 62,
    tipSpecular: 32,
    terrainShadow: 74,
    soilBrightness: 24,
    hueShift: -10,
    saturation: 112,
    brightness: 102,
    tipClamp: 52,
  },
  {
    // 09:30 Crisp Morning
    hour: 9.5,
    sunElevation: 52,
    shadowOpacity: 62,
    shadowLength: 1.05,
    rootAO: 60,
    tipSpecular: 18,
    terrainShadow: 58,
    soilBrightness: 26,
    hueShift: -2,
    saturation: 104,
    brightness: 108,
    tipClamp: 44,
  },
  {
    // 12:00 Solar Noon
    hour: 12.0,
    sunElevation: 82,
    shadowOpacity: 70,
    shadowLength: 0.45,
    rootAO: 64,
    tipSpecular: 14,
    terrainShadow: 40,
    soilBrightness: 30,
    hueShift: 0,
    saturation: 102,
    brightness: 116,
    tipClamp: 50,
  },
  {
    // 14:30 Early Afternoon
    hour: 14.5,
    sunElevation: 60,
    shadowOpacity: 62,
    shadowLength: 0.9,
    rootAO: 61,
    tipSpecular: 12,
    terrainShadow: 54,
    soilBrightness: 27,
    hueShift: -3,
    saturation: 104,
    brightness: 110,
    tipClamp: 42,
  },
  {
    // 16:30 Late Afternoon
    hour: 16.5,
    sunElevation: 32,
    shadowOpacity: 66,
    shadowLength: 1.6,
    rootAO: 64,
    tipSpecular: 20,
    terrainShadow: 74,
    soilBrightness: 24,
    hueShift: -12,
    saturation: 116,
    brightness: 100,
    tipClamp: 50,
  },
  {
    // 18:00 Sunset / Golden Hour
    hour: 18.0,
    sunElevation: 15,
    shadowOpacity: 64,
    shadowLength: 2.45,
    rootAO: 70,
    tipSpecular: 28,
    terrainShadow: 86,
    soilBrightness: 19,
    hueShift: -20,
    saturation: 122,
    brightness: 84,
    tipClamp: 56,
  },
  {
    // 19:15 Dusk / Blue Hour
    hour: 19.25,
    sunElevation: 18,
    shadowOpacity: 26,
    shadowLength: 1.9,
    rootAO: 78,
    tipSpecular: 12,
    terrainShadow: 50,
    soilBrightness: 13,
    hueShift: 16,
    saturation: 70,
    brightness: 58,
    tipClamp: 16,
  },
  {
    // 21:00 Early Night
    hour: 21.0,
    sunElevation: 32,
    shadowOpacity: 32,
    shadowLength: 1.4,
    rootAO: 83,
    tipSpecular: 10,
    terrainShadow: 54,
    soilBrightness: 10,
    hueShift: 23,
    saturation: 55,
    brightness: 44,
    tipClamp: 11,
  },
  {
    // 24:00 Midnight (exact wrap of 00:00)
    hour: 24.0,
    sunElevation: 42,
    shadowOpacity: 34,
    shadowLength: 1.25,
    rootAO: 84,
    tipSpecular: 12,
    terrainShadow: 56,
    soilBrightness: 10,
    hueShift: 24,
    saturation: 52,
    brightness: 42,
    tipClamp: 10,
  },
];

function smoothLerp(a: number, b: number, t: number): number {
  const s = t * t * (3 - 2 * t);
  return a + (b - a) * s;
}

export function formatTimeOfDay(hours: number): string {
  const clamped = Math.max(0, Math.min(24, hours));
  if (clamped >= 23.999) return '24:00';
  const totalMinutes = Math.round(clamped * 60);
  const hh = Math.floor(totalMinutes / 60) % 24;
  const mm = totalMinutes % 60;
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
}

export function getTimeOfDayPhase(hours: number): string {
  const h = ((hours % 24) + 24) % 24;
  if (h < 4.25 || h >= 21.5) return 'Night';
  if (h < 5.6) return 'Dawn';
  if (h < 7.25) return 'Sunrise';
  if (h < 10.5) return 'Morning';
  if (h < 14.0) return 'Midday';
  if (h < 16.6) return 'Afternoon';
  if (h < 18.6) return 'Golden Hr';
  if (h < 20.0) return 'Dusk';
  return 'Twilight';
}

export function computeTimeOfDayOverrides(
  hours: number
): Pick<GrassParams, TimeOfDayControlledKey> {
  const h = Math.max(0, Math.min(24, hours));

  let k0 = KEYFRAMES[0];
  let k1 = KEYFRAMES[KEYFRAMES.length - 1];
  for (let i = 0; i < KEYFRAMES.length - 1; i++) {
    if (h >= KEYFRAMES[i].hour && h <= KEYFRAMES[i + 1].hour) {
      k0 = KEYFRAMES[i];
      k1 = KEYFRAMES[i + 1];
      break;
    }
  }

  const span = Math.max(0.0001, k1.hour - k0.hour);
  const t = Math.max(0, Math.min(1, (h - k0.hour) / span));

  // Sun sweeps smoothly from 0° (East) at 06:00 through 90° (South) at 12:00 to 180° (West) at 18:00
  const sunAngle = Math.round((((h - 6) % 24) + 24) % 24 * 15) % 360;

  return {
    sunAngle,
    sunElevation: Math.round(smoothLerp(k0.sunElevation, k1.sunElevation, t)),
    shadowOpacity: Math.round(smoothLerp(k0.shadowOpacity, k1.shadowOpacity, t)),
    shadowLength: Math.round(smoothLerp(k0.shadowLength, k1.shadowLength, t) * 20) / 20,
    rootAO: Math.round(smoothLerp(k0.rootAO, k1.rootAO, t)),
    tipSpecular: Math.round(smoothLerp(k0.tipSpecular, k1.tipSpecular, t)),
    terrainShadow: Math.round(smoothLerp(k0.terrainShadow, k1.terrainShadow, t)),
    soilBrightness: Math.round(smoothLerp(k0.soilBrightness, k1.soilBrightness, t)),
    hueShift: Math.round(smoothLerp(k0.hueShift, k1.hueShift, t)),
    saturation: Math.round(smoothLerp(k0.saturation, k1.saturation, t)),
    brightness: Math.round(smoothLerp(k0.brightness, k1.brightness, t)),
    tipClamp: Math.round(smoothLerp(k0.tipClamp, k1.tipClamp, t)),
  };
}
