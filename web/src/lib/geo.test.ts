import { describe, expect, it } from "vitest";
import { validateSearchLogPayload } from "../../worker/validation";
import type { PostalArea, TimelineSegment } from "../types";
import {
  computeAerialTileMosaic,
  findNearestAppearingAreas,
  findTimelineSegmentAt,
  formatArea,
  formatMmss,
  formatMmssPrecise,
  formatPostalCode,
  gsiAerialTileUrl,
  haversineKm,
  isSevenDigitPostal,
  normalizePostalInput,
} from "./geo";

const sampleArea = (overrides: Partial<PostalArea>): PostalArea => ({
  id: 1,
  c: "8160844",
  cf: "816-0844",
  p: "福岡県",
  w: "春日市",
  t: "上白水",
  lon: 130.45,
  lat: 33.52,
  a: 624000,
  pop: 4500,
  dens: 7211,
  parts: 1,
  cnt: 2,
  avg_iou: 0.72,
  first_sec: 12.4,
  svg: "M 0 0 L 1 1",
  runs: [[12.4, 13.0, 0.72, 10]],
  ...overrides,
});

describe("postal formatting and normalization", () => {
  it("normalizes full-width digits, hyphen variants, and symbols", () => {
    expect(normalizePostalInput("〒８１６ー０８４４")).toBe("8160844");
    expect(normalizePostalInput("  100-0001 ")).toBe("1000001");
    expect(normalizePostalInput("816‐0844")).toBe("8160844");
    expect(normalizePostalInput("816−0844")).toBe("8160844");
    expect(normalizePostalInput("Chiyoda - 100")).toBe("Chiyoda100");
  });

  it("detects 7-digit postal codes and formats with hyphen", () => {
    expect(isSevenDigitPostal("8160844")).toBe(true);
    expect(isSevenDigitPostal("816-0844")).toBe(false);
    expect(isSevenDigitPostal("123456")).toBe(false);
    expect(formatPostalCode("8160844")).toBe("816-0844");
    expect(formatPostalCode("123")).toBe("123");
  });

  it("formats timestamps and surface areas", () => {
    expect(formatMmss(0)).toBe("0:00");
    expect(formatMmss(65.25)).toBe("1:05");
    expect(formatMmssPrecise(0)).toBe("00:00.0");
    expect(formatMmssPrecise(65.25)).toBe("01:05.3");
    expect(formatArea(5400)).toBe("5,400 m²");
    expect(formatArea(624_000)).toBe("0.624 km²");
    expect(formatArea(1_250_000)).toBe("1.25 km²");
  });
});

describe("geographic helpers and timeline lookup", () => {
  it("computes realistic haversine distances", () => {
    const tokyoToOsaka = haversineKm(35.6812, 139.7671, 34.7024, 135.4959);
    expect(tokyoToOsaka).toBeGreaterThan(390);
    expect(tokyoToOsaka).toBeLessThan(415);
    expect(haversineKm(35, 139, 35, 139)).toBeCloseTo(0, 6);
  });

  it("finds nearest appearing areas sorted by distance", () => {
    const areas: PostalArea[] = [
      sampleArea({ id: 10, cf: "100-0002", lat: 35.68, lon: 139.76 }),
      sampleArea({ id: 20, cf: "816-0844", lat: 33.52, lon: 130.45 }),
      sampleArea({ id: 30, cf: "101-0001", lat: 35.69, lon: 139.77 }),
    ];
    const nearest = findNearestAppearingAreas(35.681, 139.767, areas, 2);
    expect(nearest).toHaveLength(2);
    expect(nearest[0]?.area.id).toBe(10);
    expect(nearest[1]?.area.id).toBe(30);
    expect(nearest[0]?.distanceKm).toBeLessThan(nearest[1]?.distanceKm ?? 0);
  });

  it("locates active timeline segment with binary search", () => {
    const timeline: TimelineSegment[] = [
      [0.0, 1.0, 1, 0.8, 0, 100, 255, 0],
      [1.0, 2.5, 2, 0.7, 15, 200, 255, 15],
      [4.0, 5.0, 3, 0.9, -20, 300, 0, 60],
    ];
    expect(findTimelineSegmentAt(timeline, 0.5)?.[2]).toBe(1);
    expect(findTimelineSegmentAt(timeline, 1.0)?.[2]).toBe(2);
    expect(findTimelineSegmentAt(timeline, 3.0)).toBeNull();
    expect(findTimelineSegmentAt(timeline, 4.9)?.[2]).toBe(3);
  });

  it("builds valid GSI aerial tile URLs", () => {
    const url = gsiAerialTileUrl(139.7671, 35.6812, 500_000);
    expect(url).toMatch(
      /^https:\/\/cyberjapandata\.gsi\.go\.jp\/xyz\/seamlessphoto\/\d+\/\d+\/\d+\.jpg$/,
    );
  });

  it("computes centered aerial tile mosaic covering 0..100% with and without bounds", () => {
    const withBounds = computeAerialTileMosaic(
      130.45,
      33.52,
      624_000,
      [130.443, 33.514, 130.457, 33.526],
    );
    expect(withBounds.z).toBeGreaterThanOrEqual(9);
    expect(withBounds.z).toBeLessThanOrEqual(17);
    expect(withBounds.tiles.length).toBeGreaterThanOrEqual(1);
    expect(withBounds.tiles.length).toBeLessThanOrEqual(9);
    for (const tile of withBounds.tiles) {
      expect(tile.url).toMatch(
        /^https:\/\/cyberjapandata\.gsi\.go\.jp\/xyz\/seamlessphoto\/\d+\/\d+\/\d+\.jpg$/,
      );
    }
    const minLeft = Math.min(...withBounds.tiles.map((t) => t.leftPct));
    const maxRight = Math.max(...withBounds.tiles.map((t) => t.leftPct + t.sizePct));
    const minTop = Math.min(...withBounds.tiles.map((t) => t.topPct));
    const maxBottom = Math.max(...withBounds.tiles.map((t) => t.topPct + t.sizePct));
    expect(minLeft).toBeLessThanOrEqual(0.01);
    expect(maxRight).toBeGreaterThanOrEqual(99.99);
    expect(minTop).toBeLessThanOrEqual(0.01);
    expect(maxBottom).toBeGreaterThanOrEqual(99.99);

    const fallback = computeAerialTileMosaic(139.7671, 35.6812, 250_000);
    expect(fallback.z).toBeGreaterThanOrEqual(9);
    expect(fallback.z).toBeLessThanOrEqual(17);
    expect(fallback.tiles.length).toBeGreaterThanOrEqual(1);
    expect(fallback.tiles.length).toBeLessThanOrEqual(9);
  });
});

describe("validateSearchLogPayload", () => {
  it("accepts valid postal_code, text, and prefecture payloads", () => {
    const okPostal = validateSearchLogPayload({
      query: "  816-0844 ",
      query_type: "postal_code",
      matched: true,
      matched_area_id: 42,
      nearest_area_id: null,
      distance_km: null,
      lang: "ja",
    });
    expect(okPostal).toEqual({
      ok: true,
      data: {
        query: "816-0844",
        query_type: "postal_code",
        matched: 1,
        matched_area_id: 42,
        nearest_area_id: null,
        distance_km: null,
        lang: "ja",
      },
    });

    const okMiss = validateSearchLogPayload({
      query: "1000001",
      query_type: "postal_code",
      matched: false,
      nearest_area_id: 12,
      distance_km: 1.84,
      lang: "en",
    });
    expect(okMiss.ok).toBe(true);
    if (okMiss.ok) {
      expect(okMiss.data.matched).toBe(0);
      expect(okMiss.data.nearest_area_id).toBe(12);
      expect(okMiss.data.distance_km).toBe(1.84);
      expect(okMiss.data.lang).toBe("en");
    }
  });

  it("rejects malformed or abusive payloads", () => {
    expect(validateSearchLogPayload(null).ok).toBe(false);
    expect(
      validateSearchLogPayload({
        query: "",
        query_type: "postal_code",
        matched: true,
      }).ok,
    ).toBe(false);
    expect(
      validateSearchLogPayload({
        query: "x".repeat(65),
        query_type: "text",
        matched: false,
      }).ok,
    ).toBe(false);
    expect(
      validateSearchLogPayload({
        query: "bad\nline",
        query_type: "text",
        matched: false,
      }).ok,
    ).toBe(false);
    expect(
      validateSearchLogPayload({
        query: "tokyo",
        query_type: "invalid_type",
        matched: false,
      }).ok,
    ).toBe(false);
    expect(
      validateSearchLogPayload({
        query: "tokyo",
        query_type: "text",
        matched: "yes",
      }).ok,
    ).toBe(false);
    expect(
      validateSearchLogPayload({
        query: "tokyo",
        query_type: "text",
        matched: true,
        matched_area_id: -1,
      }).ok,
    ).toBe(false);
    expect(
      validateSearchLogPayload({
        query: "tokyo",
        query_type: "text",
        matched: true,
        matched_area_id: 1e300,
      }).ok,
    ).toBe(false);
    expect(
      validateSearchLogPayload({
        query: "tokyo",
        query_type: "text",
        matched: false,
        distance_km: 10000,
      }).ok,
    ).toBe(false);
    expect(
      validateSearchLogPayload({
        query: "tokyo",
        query_type: "text",
        matched: false,
        distance_km: -3,
      }).ok,
    ).toBe(false);
  });
});
