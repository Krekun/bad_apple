export type SearchQueryType = "postal_code" | "text" | "prefecture";
export type SupportedLang = "ja" | "en";

export interface ValidatedSearchLog {
  query: string;
  query_type: SearchQueryType;
  matched: 0 | 1;
  matched_area_id: number | null;
  nearest_area_id: number | null;
  distance_km: number | null;
  lang: SupportedLang;
}

const MAX_AREA_ID = 500_000;
const MAX_DISTANCE_KM = 5_000;

function hasControlChar(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (
      code < 0x20 ||
      code === 0x7f ||
      code === 0x2028 ||
      code === 0x2029 ||
      (code >= 0x202a && code <= 0x202e)
    ) {
      return true;
    }
  }
  return false;
}

function parseOptionalInt(val: unknown): number | null | "invalid" {
  if (val === undefined || val === null) {
    return null;
  }
  if (typeof val !== "number" || !Number.isSafeInteger(val) || val < 0 || val > MAX_AREA_ID) {
    return "invalid";
  }
  return val;
}

function parseOptionalNonNegFloat(val: unknown): number | null | "invalid" {
  if (val === undefined || val === null) {
    return null;
  }
  if (typeof val !== "number" || !Number.isFinite(val) || val < 0 || val > MAX_DISTANCE_KM) {
    return "invalid";
  }
  return Math.round(val * 1000) / 1000;
}

export function validateSearchLogPayload(
  raw: unknown,
): { ok: true; data: ValidatedSearchLog } | { ok: false; error: string } {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    return { ok: false, error: "invalid_body" };
  }
  const obj = raw as Record<string, unknown>;

  if (typeof obj.query !== "string") {
    return { ok: false, error: "invalid_query" };
  }
  const cleanQuery = obj.query.trim();
  if (cleanQuery.length < 1 || cleanQuery.length > 64 || hasControlChar(cleanQuery)) {
    return { ok: false, error: "invalid_query_length" };
  }

  const qt = obj.query_type;
  if (qt !== "postal_code" && qt !== "text" && qt !== "prefecture") {
    return { ok: false, error: "invalid_query_type" };
  }

  if (typeof obj.matched !== "boolean") {
    return { ok: false, error: "invalid_matched" };
  }

  const matchedAreaId = parseOptionalInt(obj.matched_area_id);
  if (matchedAreaId === "invalid") {
    return { ok: false, error: "invalid_matched_area_id" };
  }

  const nearestAreaId = parseOptionalInt(obj.nearest_area_id);
  if (nearestAreaId === "invalid") {
    return { ok: false, error: "invalid_nearest_area_id" };
  }

  const distanceKm = parseOptionalNonNegFloat(obj.distance_km);
  if (distanceKm === "invalid") {
    return { ok: false, error: "invalid_distance_km" };
  }

  const lang: SupportedLang = obj.lang === "en" ? "en" : "ja";

  return {
    ok: true,
    data: {
      query: cleanQuery,
      query_type: qt,
      matched: obj.matched ? 1 : 0,
      matched_area_id: matchedAreaId,
      nearest_area_id: nearestAreaId,
      distance_km: distanceKm,
      lang,
    },
  };
}
