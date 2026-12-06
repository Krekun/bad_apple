import { useEffect, useMemo, useRef, useState } from "react";
import type { Dict, Lang } from "../i18n";
import { formatArea, formatMmss, prefHeatmapColor } from "../lib/geo";
import type { JapanMapData, PostalArea, PrefectureStat } from "../types";
import { PlayIcon } from "./Icons";

interface PrefectureMapTabProps {
  lang: Lang;
  dict: Dict;
  prefectures: PrefectureStat[];
  areas: PostalArea[];
  mapData: JapanMapData | null;
  onJumpToArea: (area: PostalArea, sec: number) => void;
}

export function PrefectureMapTab({
  lang,
  dict,
  prefectures,
  areas,
  mapData,
  onJumpToArea,
}: PrefectureMapTabProps) {
  const [selectedCode, setSelectedCode] = useState<string>("01");
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const maxFrames = useMemo(() => Math.max(...prefectures.map((p) => p.frames), 1), [prefectures]);

  const selectedPref = prefectures.find((p) => p.code === selectedCode) ?? prefectures[0];
  const filteredAreas = useMemo(
    () => areas.filter((a) => a.p === selectedCode),
    [areas, selectedCode],
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !mapData) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const scale = 3;
    canvas.width = mapData.width * scale;
    canvas.height = mapData.height * scale;
    ctx.fillStyle = "#0d0d0f";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const selectedIdx = prefectures.findIndex((p) => p.code === selectedCode);

    for (const [x, y, pidx] of mapData.cells) {
      const pref = prefectures[pidx];
      if (!pref) continue;
      ctx.fillStyle = prefHeatmapColor(pref.frames, maxFrames);
      ctx.fillRect(x * scale, y * scale, scale, scale);
      if (pidx === selectedIdx) {
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(x * scale, y * scale, scale, scale);
      } else if (pidx === hoveredIdx) {
        ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
        ctx.fillRect(x * scale, y * scale, scale, scale);
      }
    }
  }, [mapData, prefectures, maxFrames, selectedCode, hoveredIdx]);

  const handleCanvasInteract = (e: React.MouseEvent<HTMLCanvasElement>, commitSelect: boolean) => {
    if (!mapData || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const gx = Math.floor(((e.clientX - rect.left) / rect.width) * mapData.width);
    const gy = Math.floor(((e.clientY - rect.top) / rect.height) * mapData.height);

    let bestIdx: number | null = null;
    let bestDist = 9;
    for (const [cx, cy, pidx] of mapData.cells) {
      const d = (cx - gx) * (cx - gx) + (cy - gy) * (cy - gy);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = pidx;
      }
    }
    setHoveredIdx(bestIdx);
    if (commitSelect && bestIdx !== null && prefectures[bestIdx]) {
      setSelectedCode(prefectures[bestIdx].code);
    }
  };

  const hoveredPref = hoveredIdx !== null ? prefectures[hoveredIdx] : null;

  return (
    <section className="map-layout">
      <div className="card">
        <h2 className="section-heading">{dict.mapTitle}</h2>
        <p className="map-subtitle">{dict.mapSubtitle}</p>
        <div className="heatmap-canvas-wrap">
          <canvas
            ref={canvasRef}
            className="heatmap-canvas"
            tabIndex={0}
            aria-label={dict.mapTitle}
            onMouseMove={(e) => handleCanvasInteract(e, false)}
            onMouseLeave={() => setHoveredIdx(null)}
            onClick={(e) => handleCanvasInteract(e, true)}
            onKeyDown={(e) => {
              if ((e.key === "Enter" || e.key === " ") && hoveredPref) {
                e.preventDefault();
                setSelectedCode(hoveredPref.code);
              }
            }}
          />
          {hoveredPref && (
            <div className="heatmap-tooltip">
              <strong>{lang === "ja" ? hoveredPref.name_ja : hoveredPref.name_en}</strong>:{" "}
              {hoveredPref.frames}
              {dict.mapFramesUnit} / {hoveredPref.unique_areas} {dict.mapTownsUnit}
            </div>
          )}
          <div className="heatmap-legend">
            <span>{dict.mapLegendLow}</span>
            <div className="heatmap-legend-bar" />
            <span>{dict.mapLegendHigh}</span>
          </div>
        </div>

        <div className="pref-pills">
          {prefectures.map((p) => (
            <button
              key={p.code}
              type="button"
              className={`pref-pill ${p.code === selectedCode ? "active" : ""}`}
              onClick={() => setSelectedCode(p.code)}
            >
              {lang === "ja" ? p.name_ja : p.name_en.replace(" Pref.", "")} ({p.unique_areas})
            </button>
          ))}
        </div>
      </div>

      <div className="card">
        <h3 className="map-pref-heading">
          {selectedPref
            ? `${selectedPref.code} ${selectedPref.name_ja} (${selectedPref.name_en})`
            : dict.mapSelectPrefPrompt}
        </h3>
        {selectedPref && (
          <div className="map-pref-sub">
            {selectedPref.unique_areas} {dict.mapTownsUnit} • {selectedPref.frames}{" "}
            {dict.mapFramesUnit}
          </div>
        )}
        <div className="town-list-scroll">
          {filteredAreas.map((area) => {
            const firstSec = area.runs[0]?.[0] ?? area.first_sec;
            return (
              <div key={area.id} className="town-list-row">
                <div>
                  <div className="town-row-title">
                    <span className="postal-code-sm">〒{area.cf}</span>
                    <span>
                      {area.w}
                      {area.t}
                    </span>
                  </div>
                  <div className="town-meta-sm">
                    {area.cnt}f • {formatArea(area.a)} •{" "}
                    {area.pop === 0
                      ? dict.zeroPopBadge
                      : area.pop !== null
                        ? `${area.pop.toLocaleString()} pop`
                        : "—"}
                  </div>
                </div>
                <div className="town-row-actions">
                  {area.runs.slice(0, 3).map((r, idx) => (
                    <button
                      key={`${area.id}-m-${idx}`}
                      type="button"
                      className="ts-pill"
                      onClick={() => onJumpToArea(area, r[0])}
                    >
                      <PlayIcon width={11} height={11} />
                      <span>{formatMmss(r[0])}</span>
                    </button>
                  ))}
                  {area.runs.length === 0 && (
                    <button
                      type="button"
                      className="ts-pill"
                      onClick={() => onJumpToArea(area, firstSec)}
                    >
                      <PlayIcon width={11} height={11} />
                      <span>{formatMmss(firstSec)}</span>
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
