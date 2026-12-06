import type { Lang } from "../i18n";

export interface SearchLogRequest {
  query: string;
  query_type: "postal_code" | "text" | "prefecture";
  matched: boolean;
  matched_area_id?: number | null;
  nearest_area_id?: number | null;
  distance_km?: number | null;
  lang: Lang;
}

export function logSearchEvent(payload: SearchLogRequest): void {
  const clean = payload.query.trim().slice(0, 64);
  if (!clean) return;
  void fetch("/api/search-log", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, query: clean }),
    keepalive: true,
  }).catch(() => {
    // Non-blocking analytics log: ignore network errors
  });
}
