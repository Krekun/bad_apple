import type { Lang } from "../i18n";
import type { PostalArea, PrefectureStat, TimelineSegment } from "../types";

export function normalizePostalInput(raw: string): string {
  const halfWidth = raw.replace(/[０-９]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) - 0xfee0));
  return halfWidth.replace(/[〒\-\sー－―‐−]/g, "").trim();
}

export function isSevenDigitPostal(normalized: string): boolean {
  return /^\d{7}$/.test(normalized);
}

export function formatPostalCode(digits: string): string {
  const clean = normalizePostalInput(digits);
  if (/^\d{7}$/.test(clean)) {
    return `${clean.slice(0, 3)}-${clean.slice(3)}`;
  }
  return digits;
}

export function formatMmss(sec: number): string {
  const total = Math.max(0, Math.floor(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function formatMmssPrecise(sec: number): string {
  const val = Math.max(0, sec);
  const m = Math.floor(val / 60);
  const s = val - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
}

export function formatArea(areaM2: number): string {
  if (areaM2 < 10_000) {
    return `${Math.round(areaM2).toLocaleString()} m²`;
  }
  if (areaM2 < 1_000_000) {
    return `${(areaM2 / 1_000_000).toFixed(3)} km²`;
  }
  return `${(areaM2 / 1_000_000).toFixed(2)} km²`;
}

export function formatWidth(widthM: number): string {
  if (widthM < 1000) {
    return `${Math.round(widthM)} m`;
  }
  if (widthM < 10_000) {
    return `${(widthM / 1000).toFixed(2)} km`;
  }
  return `${(widthM / 1000).toFixed(1)} km`;
}

export function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = Math.PI / 180;
  const dLat = (lat2 - lat1) * toRad;
  const dLon = (lon2 - lon1) * toRad;
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return 6371.0 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

export interface NearestAreaHit {
  area: PostalArea;
  distanceKm: number;
}

export function findNearestAppearingAreas(
  lat: number,
  lon: number,
  areas: PostalArea[],
  limit = 3,
): NearestAreaHit[] {
  const scored = areas.map((area) => ({
    area,
    distanceKm: haversineKm(lat, lon, area.lat, area.lon),
  }));
  scored.sort((a, b) => a.distanceKm - b.distanceKm);
  return scored.slice(0, limit);
}

/** O(log N) lookup of active timeline segment at playback time `sec`. */
export function findTimelineSegmentAt(
  timeline: TimelineSegment[],
  sec: number,
): TimelineSegment | null {
  let lo = 0;
  let hi = timeline.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const seg = timeline[mid];
    if (sec < seg[0]) {
      hi = mid - 1;
    } else if (sec >= seg[1]) {
      lo = mid + 1;
    } else {
      return seg;
    }
  }
  return null;
}

export interface AerialTileItem {
  url: string;
  leftPct: number;
  topPct: number;
  sizePct: number;
}

export interface AerialTileMosaic {
  z: number;
  tiles: AerialTileItem[];
}

function mercatorU(lon: number): number {
  return (lon + 180) / 360;
}

function mercatorV(lat: number): number {
  const latRad = (Math.max(-85, Math.min(85, lat)) * Math.PI) / 180;
  return (1 - Math.asinh(Math.tan(latRad)) / Math.PI) / 2;
}

export function computeAerialTileMosaic(
  lon: number,
  lat: number,
  areaM2: number,
  bounds?: [number, number, number, number],
): AerialTileMosaic {
  let uCenter: number;
  let vCenter: number;
  let spanWm: number;

  if (bounds && bounds[2] > bounds[0] && bounds[3] > bounds[1]) {
    const uMin = mercatorU(bounds[0]);
    const uMax = mercatorU(bounds[2]);
    const vMin = mercatorV(bounds[3]);
    const vMax = mercatorV(bounds[1]);
    uCenter = 0.5 * (uMin + uMax);
    vCenter = 0.5 * (vMin + vMax);
    spanWm = Math.max(uMax - uMin, vMax - vMin, 1e-7);
  } else {
    const spanM = Math.max(Math.sqrt(Math.max(areaM2, 100)), 80);
    const cosLat = Math.max(Math.cos((lat * Math.PI) / 180), 0.1);
    uCenter = mercatorU(lon);
    vCenter = mercatorV(lat);
    spanWm = Math.max(spanM / (40075016.686 * cosLat), 1e-7);
  }

  // Polygon fills 70% (84 / 120) of viewBox="-10 -10 120 120"
  const viewWm = spanWm / 0.7;
  const z = Math.max(9, Math.min(17, Math.ceil(Math.log2(220 / (viewWm * 256)))));
  const n = 2 ** z;
  const u0 = uCenter - viewWm / 2;
  const v0 = vCenter - viewWm / 2;
  const u1 = uCenter + viewWm / 2;
  const v1 = vCenter + viewWm / 2;

  const tx0 = Math.max(0, Math.min(n - 1, Math.floor(u0 * n)));
  const tx1 = Math.max(0, Math.min(n - 1, Math.floor((u1 - 1e-12) * n)));
  const ty0 = Math.max(0, Math.min(n - 1, Math.floor(v0 * n)));
  const ty1 = Math.max(0, Math.min(n - 1, Math.floor((v1 - 1e-12) * n)));

  const sizePct = (1 / (viewWm * n)) * 100;
  const tiles: AerialTileItem[] = [];
  for (let ty = ty0; ty <= ty1; ty++) {
    const topPct = ((ty / n - v0) / viewWm) * 100;
    for (let tx = tx0; tx <= tx1; tx++) {
      const leftPct = ((tx / n - u0) / viewWm) * 100;
      tiles.push({
        url: `https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/${z}/${tx}/${ty}.jpg`,
        leftPct,
        topPct,
        sizePct,
      });
    }
  }
  return { z, tiles };
}

export function gsiAerialTileUrl(lon: number, lat: number, areaM2: number): string {
  const spanM = Math.max(Math.sqrt(Math.max(areaM2, 100)), 80);
  const cosLat = Math.max(Math.cos((lat * Math.PI) / 180), 0.1);
  const zFloat = Math.log2(Math.max((156543.03392 * cosLat) / (spanM / 220), 1));
  const z = Math.max(10, Math.min(17, Math.floor(zFloat)));
  const n = 2 ** z;
  const tx = Math.max(0, Math.min(n - 1, Math.floor(((lon + 180) / 360) * n)));
  const latRad = (Math.max(-85, Math.min(85, lat)) * Math.PI) / 180;
  const ty = Math.max(
    0,
    Math.min(n - 1, Math.floor(((1 - Math.asinh(Math.tan(latRad)) / Math.PI) / 2) * n)),
  );
  return `https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/${z}/${tx}/${ty}.jpg`;
}

export function googleMapsUrl(lat: number, lon: number): string {
  return `https://www.google.com/maps?q=${lat.toFixed(6)},${lon.toFixed(6)}`;
}

export function gsiMapsUrl(lat: number, lon: number): string {
  return `https://maps.gsi.go.jp/#15/${lat.toFixed(6)}/${lon.toFixed(6)}/&base=seamlessphoto`;
}

export function buildDeepLinkUrl(postalCodeDigits: string, sec: number, lang: Lang): string {
  if (typeof window === "undefined") {
    return `?code=${postalCodeDigits}&t=${Math.floor(sec)}&lang=${lang}`;
  }
  const url = new URL(window.location.href);
  url.search = "";
  url.searchParams.set("code", postalCodeDigits);
  url.searchParams.set("t", String(Math.floor(sec)));
  url.searchParams.set("lang", lang);
  return url.toString();
}

export function buildXShareUrl(
  area: PostalArea,
  pref: PrefectureStat | undefined,
  sec: number,
  lang: Lang,
): string {
  const deepLink = buildDeepLinkUrl(area.c, sec, lang);
  const mmss = formatMmss(sec);
  const prefJa = pref?.name_ja ?? "";
  const prefEn = pref?.name_en ?? "";
  const text =
    lang === "ja"
      ? `Bad Apple!! × 日本の郵便番号ポリゴン：${mmss} に 〒${area.cf} ${prefJa}${area.w}${area.t} が登場！`
      : `Bad Apple!! × Japanese Postal Codes: 〒${area.cf} (${prefEn}) appears at ${mmss}!`;
  const intent = new URL("https://twitter.com/intent/tweet");
  intent.searchParams.set("text", text);
  intent.searchParams.set("url", deepLink);
  return intent.toString();
}

export function prefHeatmapColor(frames: number, maxFrames: number): string {
  if (frames <= 0) return "rgb(31, 31, 35)";
  const t = Math.log1p(frames) / Math.log1p(Math.max(maxFrames, 1));
  const stops: [number, [number, number, number]][] = [
    [0.0, [62, 62, 68]],
    [0.35, [118, 118, 124]],
    [0.72, [182, 182, 186]],
    [1.0, [234, 234, 230]],
  ];
  const x = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (x <= t1) {
      const u = (x - t0) / Math.max(t1 - t0, 1e-6);
      const r = Math.round(c0[0] + (c1[0] - c0[0]) * u);
      const g = Math.round(c0[1] + (c1[1] - c0[1]) * u);
      const b = Math.round(c0[2] + (c1[2] - c0[2]) * u);
      return `rgb(${r}, ${g}, ${b})`;
    }
  }
  return "rgb(234, 234, 230)";
}
