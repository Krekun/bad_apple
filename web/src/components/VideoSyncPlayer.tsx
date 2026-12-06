import { useEffect, useRef, useState } from "react";
import { YOUTUBE_VIDEO_ID } from "../config";
import type { Dict, Lang } from "../i18n";
import {
  computeAerialTileMosaic,
  findTimelineSegmentAt,
  formatArea,
  formatMmss,
  formatMmssPrecise,
  formatWidth,
  googleMapsUrl,
} from "../lib/geo";
import type { PostalArea, PrefectureStat, SiteMeta, TimelineSegment } from "../types";
import { ArrowUpRightIcon, PauseIcon, PlayIcon } from "./Icons";

interface VideoSyncPlayerProps {
  lang: Lang;
  dict: Dict;
  meta: SiteMeta;
  timeline: TimelineSegment[];
  areaById: Map<number, PostalArea>;
  prefByCode: Map<string, PrefectureStat>;
  currentSec: number;
  onTimeChange: (sec: number) => void;
  selectedArea: PostalArea | null;
  onSelectArea: (area: PostalArea) => void;
  seekNonce: number;
}

export function VideoSyncPlayer({
  lang: _lang,
  dict,
  meta,
  timeline,
  areaById,
  prefByCode,
  currentSec,
  onTimeChange,
  selectedArea,
  onSelectArea,
  seekNonce,
}: VideoSyncPlayerProps) {
  const [playing, setPlaying] = useState(false);
  const ytHostRef = useRef<HTMLDivElement | null>(null);
  const ytPlayerRef = useRef<YTPlayer | null>(null);
  const currentSecRef = useRef(currentSec);
  currentSecRef.current = currentSec;
  const lastHandledSeekNonceRef = useRef(0);
  const lastPolledRef = useRef(0);
  const suppressPollUntilRef = useRef(0);
  const isScrubbingRef = useRef(false);
  const [ytReady, setYtReady] = useState(false);
  const [ytBlocked, setYtBlocked] = useState(false);
  const totalSec = meta.main_duration_sec + meta.outro_duration_sec;

  const useYoutubeEmbed = Boolean(YOUTUBE_VIDEO_ID) && !ytBlocked;

  // Load YouTube IFrame API when YOUTUBE_VIDEO_ID is configured, with blocked-API fallback
  useEffect(() => {
    const host = ytHostRef.current;
    if (!useYoutubeEmbed || !host) return;

    let cancelled = false;
    const mountEl = document.createElement("div");
    host.replaceChildren(mountEl);

    const readyTimeout = window.setTimeout(() => {
      if (!cancelled && !ytPlayerRef.current) {
        setYtBlocked(true);
      }
    }, 8000);

    const initPlayer = () => {
      if (cancelled || !window.YT?.Player) return;
      ytPlayerRef.current = new window.YT.Player(mountEl, {
        videoId: YOUTUBE_VIDEO_ID,
        width: "100%",
        height: "100%",
        playerVars: {
          rel: 0,
          modestbranding: 1,
          playsinline: 1,
          origin: window.location.origin,
        },
        events: {
          onReady: (ev) => {
            if (cancelled) return;
            window.clearTimeout(readyTimeout);
            const target = ev?.target ?? ytPlayerRef.current;
            const startAt = Math.max(0, currentSecRef.current);
            if (startAt > 0.1 && target?.cueVideoById) {
              lastPolledRef.current = startAt;
              suppressPollUntilRef.current = performance.now() + 450;
              target.cueVideoById({ videoId: YOUTUBE_VIDEO_ID, startSeconds: startAt });
            }
            setYtReady(true);
          },
          onError: () => {
            if (!cancelled) {
              window.clearTimeout(readyTimeout);
              setYtBlocked(true);
            }
          },
        },
      });
    };

    if (window.YT?.Player) {
      initPlayer();
    } else {
      window.onYouTubeIframeAPIReady = initPlayer;
      if (!document.querySelector('script[src="https://www.youtube.com/iframe_api"]')) {
        const tag = document.createElement("script");
        tag.src = "https://www.youtube.com/iframe_api";
        tag.onerror = () => {
          if (!cancelled) {
            window.clearTimeout(readyTimeout);
            setYtBlocked(true);
          }
        };
        document.head.appendChild(tag);
      }
    }

    return () => {
      cancelled = true;
      window.clearTimeout(readyTimeout);
      ytPlayerRef.current?.destroy();
      ytPlayerRef.current = null;
      host.replaceChildren();
      setYtReady(false);
    };
  }, [useYoutubeEmbed]);

  // Poll YouTube playback time at ~8Hz without clobbering paused initial preview/deep-link time
  useEffect(() => {
    if (!ytReady) return;
    const timer = window.setInterval(() => {
      const p = ytPlayerRef.current;
      if (!p || isScrubbingRef.current || performance.now() < suppressPollUntilRef.current) return;
      const t = p.getCurrentTime();
      if (!Number.isFinite(t)) return;
      const isYtPlaying = p.getPlayerState?.() === 1;
      const scrubbedWhilePaused = Math.abs(t - lastPolledRef.current) > 0.15;
      lastPolledRef.current = t;
      if (isYtPlaying || scrubbedWhilePaused) {
        onTimeChange(t);
      }
    }, 125);
    return () => window.clearInterval(timer);
  }, [ytReady, onTimeChange]);

  // Programmatic seek on YouTube only when seekNonce increments
  useEffect(() => {
    if (!ytReady || seekNonce === 0 || seekNonce === lastHandledSeekNonceRef.current) return;
    lastHandledSeekNonceRef.current = seekNonce;
    const targetSec = currentSecRef.current;
    lastPolledRef.current = targetSec;
    suppressPollUntilRef.current = performance.now() + 450;
    ytPlayerRef.current?.seekTo(targetSec, true);
    ytPlayerRef.current?.playVideo();
  }, [seekNonce, ytReady]);

  // Local timeline preview playback timer when YouTube is unset or blocked
  useEffect(() => {
    if (useYoutubeEmbed || !playing) return;
    let last = performance.now();
    let raf = 0;
    const step = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      onTimeChange(currentSec + dt >= totalSec ? 0 : currentSec + dt);
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [useYoutubeEmbed, playing, currentSec, totalSec, onTimeChange]);

  const activeSeg = findTimelineSegmentAt(timeline, currentSec);
  const segArea = activeSeg ? (areaById.get(activeSeg[2]) ?? null) : null;
  const displayArea = segArea ?? selectedArea;
  const displayPref = displayArea ? prefByCode.get(displayArea.p) : undefined;
  const fgColor = activeSeg ? activeSeg[6] : 255;
  const isLightStage = fgColor !== 255;

  // Debounce GSI aerial tile loads while frames change rapidly during playback
  const [settledArea, setSettledArea] = useState<PostalArea | null>(displayArea);
  const hasSettledRef = useRef(displayArea !== null);
  useEffect(() => {
    if (!displayArea) {
      hasSettledRef.current = false;
      setSettledArea(null);
      return;
    }
    if (!hasSettledRef.current) {
      hasSettledRef.current = true;
      setSettledArea(displayArea);
      return;
    }
    const timer = window.setTimeout(() => {
      setSettledArea(displayArea);
    }, 280);
    return () => window.clearTimeout(timer);
  }, [displayArea]);

  const aerialArea = settledArea ?? displayArea;
  const aerialMosaic = aerialArea
    ? computeAerialTileMosaic(aerialArea.lon, aerialArea.lat, aerialArea.a, aerialArea.b)
    : null;

  return (
    <section className="player-grid">
      <div className="card">
        <div className="video-stage">
          {useYoutubeEmbed ? (
            <div ref={ytHostRef} className="yt-host" />
          ) : (
            <div className="preview-stage">
              <div
                className="preview-canvas"
                style={{ background: isLightStage ? "#e4e4df" : "#0e0e10" }}
              >
                {displayArea ? (
                  <svg
                    viewBox="0 0 100 100"
                    className="preview-polygon-svg"
                    style={{
                      transform: activeSeg ? `rotate(${activeSeg[4]}deg)` : undefined,
                    }}
                    role="img"
                    aria-label={`Postal area ${displayArea.cf}`}
                  >
                    <title>{`Postal area ${displayArea.cf}`}</title>
                    <path d={displayArea.svg} fill={isLightStage ? "#111113" : "#eaeae6"} />
                  </svg>
                ) : (
                  <span
                    className="blank-frame-note"
                    style={{ color: isLightStage ? "#4b4b52" : "#8b8b93" }}
                  >
                    {dict.blankFrameNote}
                  </span>
                )}
                {activeSeg && (
                  <div className="stage-width-tag">Width {formatWidth(activeSeg[5])}</div>
                )}
              </div>

              <div className="preview-side">
                <div>
                  <div className="hud-kicker">SINGLE POLYGON</div>
                  <div className="hud-postal">{displayArea ? `〒${displayArea.cf}` : "—"}</div>
                  <div className="hud-place">
                    {displayPref?.name_ja}
                    {displayArea?.w}
                  </div>
                  <div className="hud-town">{displayArea?.t}</div>
                </div>
                <div>
                  {activeSeg && (
                    <>
                      <div className="hud-iou">IoU {(activeSeg[3] * 100).toFixed(1)}%</div>
                      <div className="hud-meta">Rot {activeSeg[4].toFixed(1)}°</div>
                    </>
                  )}
                  <div className="hud-time">{formatMmssPrecise(currentSec)}</div>
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="controls-bar">
          {!useYoutubeEmbed && (
            <button type="button" className="btn primary sm" onClick={() => setPlaying((p) => !p)}>
              {playing ? <PauseIcon /> : <PlayIcon />}
              <span>{playing ? dict.pauseBtn : dict.playBtn}</span>
            </button>
          )}
          <input
            type="range"
            className="scrubber"
            min={0}
            max={totalSec}
            step={0.1}
            value={Math.min(currentSec, totalSec)}
            onPointerDown={() => {
              isScrubbingRef.current = true;
            }}
            onPointerUp={() => {
              isScrubbingRef.current = false;
              if (ytReady) {
                lastPolledRef.current = currentSecRef.current;
                suppressPollUntilRef.current = performance.now() + 450;
                ytPlayerRef.current?.seekTo(currentSecRef.current, true);
              }
            }}
            onPointerCancel={() => {
              isScrubbingRef.current = false;
            }}
            onChange={(e) => {
              const t = Number(e.target.value);
              onTimeChange(t);
              if (ytReady) {
                lastPolledRef.current = t;
                suppressPollUntilRef.current = performance.now() + 450;
                ytPlayerRef.current?.seekTo(t, !isScrubbingRef.current);
              }
            }}
            aria-label="Timeline scrubber"
          />
          <span className="time-readout">
            {formatMmss(currentSec)} / {formatMmss(totalSec)}
          </span>
        </div>

        {!useYoutubeEmbed && (
          <div className="preview-banner">
            <strong>{dict.previewBannerTitle}</strong> — {dict.previewBannerDesc}
          </div>
        )}
      </div>

      {/* Right Column: Active Town Inspector Card */}
      <div className="card">
        <div className="card-kicker">
          {dict.activeTownTitle} • {formatMmssPrecise(currentSec)}
        </div>

        {displayArea ? (
          <>
            <div className="town-card-header">
              <div>
                <div className="postal-code-lg">〒{displayArea.cf}</div>
                <div className="town-name-lg">
                  {displayPref?.name_ja}
                  {displayArea.w}
                </div>
                <div className="town-sub-md">
                  {displayArea.t} ({displayPref?.name_en})
                </div>
              </div>
              {displayArea.parts >= 2 && (
                <span className="mono-pill">
                  {dict.partsLabel} ×{displayArea.parts}
                </span>
              )}
            </div>

            <div className="stat-grid-2x2">
              <div>
                <div className="stat-label">{dict.popLabel}</div>
                <div className="stat-value">
                  {displayArea.pop === null
                    ? "—"
                    : displayArea.pop === 0
                      ? dict.zeroPopBadge
                      : displayArea.pop.toLocaleString()}
                </div>
              </div>
              <div>
                <div className="stat-label">{dict.densLabel}</div>
                <div className="stat-value">
                  {displayArea.dens !== null
                    ? `${Math.round(displayArea.dens).toLocaleString()} /km²`
                    : "—"}
                </div>
              </div>
              <div>
                <div className="stat-label">{dict.areaLabel}</div>
                <div className="stat-value">{formatArea(displayArea.a)}</div>
              </div>
              <div>
                <div className="stat-label">{activeSeg ? dict.iouLabel : dict.widthLabel}</div>
                <div className="stat-value">
                  {activeSeg
                    ? `${(activeSeg[3] * 100).toFixed(1)}% (Rot ${activeSeg[4].toFixed(0)}°)`
                    : `${displayArea.cnt}f`}
                </div>
              </div>
            </div>

            <div className="preview-thumbs-row">
              <div className="svg-thumb-box">
                <svg viewBox="0 0 100 100" width="100%" height="100%" aria-hidden="true">
                  <path d={displayArea.svg} fill="#eaeae6" />
                </svg>
              </div>
              {aerialArea && (
                <div
                  className="aerial-thumb-box"
                  role="img"
                  aria-label={`${prefByCode.get(aerialArea.p)?.name_ja ?? ""}${aerialArea.w}${aerialArea.t}`}
                >
                  {aerialMosaic?.tiles.map((tile) => (
                    <img
                      key={tile.url}
                      src={tile.url}
                      alt=""
                      aria-hidden="true"
                      className="aerial-tile-img"
                      onError={(e) => {
                        e.currentTarget.style.display = "none";
                      }}
                      style={{
                        left: `${tile.leftPct}%`,
                        top: `${tile.topPct}%`,
                        width: `${tile.sizePct + 0.4}%`,
                        height: `${tile.sizePct + 0.4}%`,
                      }}
                      loading="lazy"
                    />
                  ))}
                  <svg
                    viewBox="-10 -10 120 120"
                    className="aerial-polygon-overlay"
                    aria-hidden="true"
                  >
                    <path d={aerialArea.svg} className="aerial-polygon-halo" />
                    <path d={aerialArea.svg} className="aerial-polygon-fill" />
                  </svg>
                  <div className="aerial-caption">
                    {dict.aerialTitle} ({aerialArea.lat.toFixed(2)}°N, {aerialArea.lon.toFixed(2)}
                    °E)
                  </div>
                </div>
              )}
            </div>

            <div className="appearances-block">
              <div className="stat-label">{dict.appearancesLabel}</div>
              <div className="ts-pills">
                {displayArea.runs.slice(0, 12).map((run, idx) => (
                  <button
                    key={`${displayArea.id}-r-${idx}`}
                    type="button"
                    className="ts-pill"
                    onClick={() => {
                      onSelectArea(displayArea);
                      onTimeChange(run[0]);
                      if (ytReady) {
                        lastPolledRef.current = run[0];
                        suppressPollUntilRef.current = performance.now() + 450;
                        ytPlayerRef.current?.seekTo(run[0], true);
                        ytPlayerRef.current?.playVideo();
                      }
                    }}
                  >
                    <PlayIcon width={11} height={11} />
                    <span>
                      {formatMmss(run[0])} ({Math.round(run[2] * 100)}%)
                    </span>
                  </button>
                ))}
              </div>
            </div>

            <div className="card-actions">
              <a
                className="btn sm"
                href={googleMapsUrl(displayArea.lat, displayArea.lon)}
                target="_blank"
                rel="noreferrer"
              >
                <span>{dict.googleMaps}</span>
                <ArrowUpRightIcon />
              </a>
            </div>
          </>
        ) : (
          <p className="search-empty">{dict.blankFrameNote}</p>
        )}
      </div>
    </section>
  );
}

interface YTPlayer {
  seekTo: (seconds: number, allowSeekAhead: boolean) => void;
  cueVideoById?: (opts: { videoId: string; startSeconds?: number }) => void;
  getCurrentTime: () => number;
  getPlayerState?: () => number;
  playVideo: () => void;
  destroy: () => void;
}

declare global {
  interface Window {
    YT?: {
      Player: new (
        el: HTMLElement | string,
        opts: {
          videoId: string;
          width?: string | number;
          height?: string | number;
          playerVars?: Record<string, number | string>;
          events?: { onReady?: (ev?: { target: YTPlayer }) => void; onError?: () => void };
        },
      ) => YTPlayer;
    };
    onYouTubeIframeAPIReady?: () => void;
  }
}
