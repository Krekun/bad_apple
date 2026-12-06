import { memo, useRef, useState } from "react";
import type { Dict, Lang } from "../i18n";
import {
  type NearestAreaHit,
  findNearestAppearingAreas,
  formatArea,
  formatMmss,
  formatPostalCode,
  isSevenDigitPostal,
  normalizePostalInput,
} from "../lib/geo";
import { logSearchEvent } from "../lib/searchLog";
import type { PostalArea, PrefectureStat, ZipShardItem } from "../types";
import { CloseIcon, MapPinIcon, PlayIcon, SearchIcon } from "./Icons";

interface SearchPanelProps {
  lang: Lang;
  dict: Dict;
  areas: PostalArea[];
  prefByCode: Map<string, PrefectureStat>;
  onSelectAreaAndJump: (area: PostalArea, sec: number) => void;
}

interface MissState {
  searchedCode: string;
  matchedZipItem: ZipShardItem | null;
  nearest: NearestAreaHit[];
}

export const SearchPanel = memo(function SearchPanel({
  lang,
  dict,
  areas,
  prefByCode,
  onSelectAreaAndJump,
}: SearchPanelProps) {
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<PostalArea[] | null>(null);
  const [missState, setMissState] = useState<MissState | null>(null);
  const [searching, setSearching] = useState(false);
  const requestIdRef = useRef(0);

  const runSearch = async (rawQuery: string) => {
    const reqId = ++requestIdRef.current;
    const trimmed = rawQuery.trim();
    setQuery(rawQuery);
    if (!trimmed) {
      setHits(null);
      setMissState(null);
      setSearching(false);
      return;
    }

    const norm = normalizePostalInput(trimmed);
    const lower = trimmed.toLowerCase();

    // 1. Search appearing areas first
    const matched = areas.filter((a) => {
      const pref = prefByCode.get(a.p);
      const prefJa = pref?.name_ja ?? "";
      const prefEn = (pref?.name_en ?? "").toLowerCase();
      if (norm && a.c.includes(norm)) return true;
      const fullJa = `${prefJa}${a.w}${a.t}`.toLowerCase();
      return fullJa.includes(lower) || prefEn.includes(lower);
    });

    if (matched.length > 0) {
      setMissState(null);
      setHits(matched.slice(0, 30));
      setSearching(false);
      const exactPostal = isSevenDigitPostal(norm);
      logSearchEvent({
        query: trimmed,
        query_type: exactPostal ? "postal_code" : "text",
        matched: true,
        matched_area_id: matched[0].id,
        lang,
      });
      return;
    }

    // 2. If 7-digit postal code did not appear, look up prefix shard for nearest town
    if (isSevenDigitPostal(norm)) {
      setHits(null);
      setSearching(true);
      try {
        const prefix = norm.slice(0, 2);
        const resp = await fetch(`/data/zip_prefix/${prefix}.json`);
        if (reqId !== requestIdRef.current) return;
        let foundItem: ZipShardItem | null = null;
        if (resp.ok) {
          const items = (await resp.json()) as ZipShardItem[];
          if (reqId !== requestIdRef.current) return;
          foundItem = items.find((it) => it[0] === norm) ?? null;
        }

        if (foundItem) {
          const [, , , , lon, lat] = foundItem;
          const nearest = findNearestAppearingAreas(lat, lon, areas, 3);
          setMissState({
            searchedCode: norm,
            matchedZipItem: foundItem,
            nearest,
          });
          logSearchEvent({
            query: norm,
            query_type: "postal_code",
            matched: false,
            nearest_area_id: nearest[0]?.area.id ?? null,
            distance_km: nearest[0]?.distanceKm ?? null,
            lang,
          });
        } else {
          setMissState({
            searchedCode: norm,
            matchedZipItem: null,
            nearest: [],
          });
          logSearchEvent({
            query: norm,
            query_type: "postal_code",
            matched: false,
            lang,
          });
        }
      } catch {
        if (reqId !== requestIdRef.current) return;
        setMissState({
          searchedCode: norm,
          matchedZipItem: null,
          nearest: [],
        });
      } finally {
        if (reqId === requestIdRef.current) {
          setSearching(false);
        }
      }
      return;
    }

    // 3. Text search miss (log bucketed placeholder instead of raw unmatched free text)
    setMissState(null);
    setHits([]);
    setSearching(false);
    logSearchEvent({
      query: "(text-miss)",
      query_type: "text",
      matched: false,
      lang,
    });
  };

  const samples = ["816-0844", "132-0025", "604-0851", "461-0006", "京都"];

  return (
    <section className="card search-box-card" aria-label={dict.searchHeading}>
      <h2 className="section-heading">
        <SearchIcon className="icon-muted" />
        <span>{dict.searchHeading}</span>
      </h2>

      <form
        className="search-form"
        onSubmit={(e) => {
          e.preventDefault();
          void runSearch(query);
        }}
      >
        <input
          type="text"
          className="search-input"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={dict.searchPlaceholder}
          aria-label={dict.searchPlaceholder}
        />
        <button type="submit" className="btn primary" disabled={searching}>
          <SearchIcon width={14} height={14} />
          <span>{dict.searchButton}</span>
        </button>
        {(hits !== null || missState !== null || query) && (
          <button
            type="button"
            className="btn"
            onClick={() => {
              requestIdRef.current += 1;
              setSearching(false);
              setQuery("");
              setHits(null);
              setMissState(null);
            }}
          >
            <CloseIcon width={14} height={14} />
            <span>{dict.searchClear}</span>
          </button>
        )}
      </form>

      <div className="sample-row">
        <span>{dict.sampleLabel}</span>
        {samples.map((s) => (
          <button
            key={s}
            type="button"
            className="chip-btn"
            onClick={() => {
              void runSearch(s);
            }}
          >
            {s}
          </button>
        ))}
        <span className="sample-hint">— {dict.searchHint}</span>
      </div>

      {hits !== null && hits.length === 0 && <p className="search-empty">{dict.searchNoResults}</p>}

      {hits !== null && hits.length > 0 && (
        <div className="search-results-grid">
          {hits.map((area) => {
            const pref = prefByCode.get(area.p);
            return (
              <div key={area.id} className="result-card">
                <div className="town-card-header">
                  <div>
                    <div className="postal-code-md">〒{area.cf}</div>
                    <div className="town-name-md">
                      {pref?.name_ja}
                      {area.w}
                      {area.t}
                    </div>
                    <div className="town-meta-sm">
                      {pref?.name_en} • {area.cnt}f •{" "}
                      {area.pop === 0
                        ? dict.zeroPopBadge
                        : area.pop !== null
                          ? `${area.pop.toLocaleString()} pop`
                          : "—"}{" "}
                      • {formatArea(area.a)}
                    </div>
                  </div>
                  <svg
                    viewBox="0 0 100 100"
                    width={56}
                    height={56}
                    aria-hidden="true"
                    className="silhouette-mini"
                  >
                    <path d={area.svg} />
                  </svg>
                </div>

                <div className="ts-pills">
                  {area.runs.slice(0, 6).map((run, idx) => (
                    <button
                      key={`${area.id}-${idx}`}
                      type="button"
                      className="ts-pill"
                      onClick={() => onSelectAreaAndJump(area, run[0])}
                    >
                      <PlayIcon width={11} height={11} />
                      <span>
                        {formatMmss(run[0])} ({Math.round(run[2] * 100)}%)
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {missState !== null && (
        <div className="miss-banner">
          <div className="miss-title">
            〒{formatPostalCode(missState.searchedCode)} — {dict.searchMissTitle}
          </div>
          {missState.matchedZipItem && (
            <div className="miss-subaddress">
              {prefByCode.get(missState.matchedZipItem[1])?.name_ja}
              {missState.matchedZipItem[2]}
              {missState.matchedZipItem[3]}
              {missState.matchedZipItem[6] !== null &&
                ` (${missState.matchedZipItem[6].toLocaleString()} pop)`}
            </div>
          )}

          {missState.nearest.length > 0 ? (
            <>
              <div className="miss-nearest-heading">
                <MapPinIcon />
                <span>{dict.searchMissNearest}</span>
              </div>
              <div className="search-results-grid">
                {missState.nearest.map(({ area, distanceKm }) => {
                  const pref = prefByCode.get(area.p);
                  const firstSec = area.runs[0]?.[0] ?? area.first_sec;
                  return (
                    <div key={area.id} className="result-card">
                      <div className="miss-hit-top">
                        <span className="postal-code-md">〒{area.cf}</span>
                        <span className="mono-pill">
                          {distanceKm.toFixed(1)} {dict.distanceAway}
                        </span>
                      </div>
                      <div className="town-name-sm">
                        {pref?.name_ja}
                        {area.w}
                        {area.t}
                      </div>
                      <div className="ts-pills">
                        <button
                          type="button"
                          className="ts-pill"
                          onClick={() => onSelectAreaAndJump(area, firstSec)}
                        >
                          <PlayIcon width={11} height={11} />
                          <span>
                            {formatMmss(firstSec)} ({dict.jumpToTime})
                          </span>
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          ) : (
            <p className="search-empty">{dict.searchMissNoPref}</p>
          )}
        </div>
      )}
    </section>
  );
});
