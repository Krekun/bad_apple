import { useCallback, useEffect, useMemo, useState } from "react";
import { type AppTab, Header } from "./components/Header";
import { ArrowUpRightIcon } from "./components/Icons";
import { PrefectureMapTab } from "./components/PrefectureMapTab";
import { SearchPanel } from "./components/SearchPanel";
import { VideoSyncPlayer } from "./components/VideoSyncPlayer";
import { type Lang, detectInitialLang, getDict } from "./i18n";
import { normalizePostalInput } from "./lib/geo";
import type { JapanMapData, PostalArea, PrefectureStat, SiteData } from "./types";

export function App() {
  const [lang, setLang] = useState<Lang>(() => detectInitialLang());
  const [activeTab, setActiveTab] = useState<AppTab>("player");
  const [siteData, setSiteData] = useState<SiteData | null>(null);
  const [mapData, setMapData] = useState<JapanMapData | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [currentSec, setCurrentSec] = useState<number>(10.0);
  const [selectedArea, setSelectedArea] = useState<PostalArea | null>(null);
  const [seekNonce, setSeekNonce] = useState<number>(0);

  const dict = getDict(lang);

  const handleChangeLang = useCallback((nextLang: Lang) => {
    setLang(nextLang);
    try {
      window.localStorage.setItem("bap_lang", nextLang);
    } catch {
      // Ignore storage errors
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      fetch("/data/site_data.json").then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<SiteData>;
      }),
      fetch("/data/japan_map.json").then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<JapanMapData>;
      }),
    ])
      .then(([site, jmap]) => {
        if (cancelled) return;
        setSiteData(site);
        setMapData(jmap);

        // Apply URL deep links (?code=...&t=...)
        const params = new URLSearchParams(window.location.search);
        const qCode = params.get("code");
        const qTime = params.get("t");
        let targetSec = 10.0;
        if (qTime !== null && Number.isFinite(Number(qTime)) && Number(qTime) >= 0) {
          targetSec = Number(qTime);
        } else if (qCode) {
          const clean = normalizePostalInput(qCode);
          const match = site.areas.find((a) => a.c === clean);
          if (match) {
            setSelectedArea(match);
            targetSec = match.runs[0]?.[0] ?? match.first_sec;
          }
        }
        setCurrentSec(targetSec);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const areaById = useMemo(() => {
    const m = new Map<number, PostalArea>();
    if (siteData) {
      for (const a of siteData.areas) m.set(a.id, a);
    }
    return m;
  }, [siteData]);

  const prefByCode = useMemo(() => {
    const m = new Map<string, PrefectureStat>();
    if (siteData) {
      for (const p of siteData.prefectures) m.set(p.code, p);
    }
    return m;
  }, [siteData]);

  const jumpToArea = useCallback((area: PostalArea, sec: number) => {
    setSelectedArea(area);
    setCurrentSec(sec);
    setSeekNonce((n) => n + 1);
    setActiveTab("player");
  }, []);

  return (
    <div className="app-shell">
      <Header
        lang={lang}
        onChangeLang={handleChangeLang}
        activeTab={activeTab}
        onChangeTab={setActiveTab}
        dict={dict}
      />

      <main className="main-content">
        <div className="container">
          {error && <div className="card card-error">Failed to load dataset: {error}</div>}

          {!siteData && !error && <div className="card card-loading">Loading dataset...</div>}

          {siteData && (
            <div hidden={activeTab !== "player"}>
              <SearchPanel
                lang={lang}
                dict={dict}
                areas={siteData.areas}
                prefByCode={prefByCode}
                onSelectAreaAndJump={jumpToArea}
              />
              <VideoSyncPlayer
                lang={lang}
                dict={dict}
                meta={siteData.meta}
                timeline={siteData.timeline}
                areaById={areaById}
                prefByCode={prefByCode}
                currentSec={currentSec}
                onTimeChange={setCurrentSec}
                selectedArea={selectedArea}
                onSelectArea={setSelectedArea}
                seekNonce={seekNonce}
              />
            </div>
          )}

          {siteData && activeTab === "map" && (
            <PrefectureMapTab
              lang={lang}
              dict={dict}
              prefectures={siteData.prefectures}
              areas={siteData.areas}
              mapData={mapData}
              onJumpToArea={jumpToArea}
            />
          )}
        </div>
      </main>

      <footer className="site-footer">
        <div className="footer-dataset">
          <span className="footer-dataset-label">{dict.footerDatasetLabel}</span>
          <a
            className="footer-dataset-link"
            href="https://postal-data.kuretan-lab.com/"
            target="_blank"
            rel="noreferrer"
          >
            <span>{dict.footerDatasetSite}</span>
            <ArrowUpRightIcon width={12} height={12} />
          </a>
          <a
            className="footer-dataset-link"
            href="https://github.com/Krekun/jp-postal-polygons"
            target="_blank"
            rel="noreferrer"
          >
            <span>{dict.footerDatasetGithub}</span>
            <ArrowUpRightIcon width={12} height={12} />
          </a>
          <a
            className="footer-dataset-link"
            href="https://github.com/Krekun/jp-postal-polygons/releases/tag/v2026.12"
            target="_blank"
            rel="noreferrer"
          >
            <span>{dict.footerDatasetRelease}</span>
            <ArrowUpRightIcon width={12} height={12} />
          </a>
          <a
            className="footer-dataset-link"
            href="https://huggingface.co/datasets/Krekun/jp-postal-polygons"
            target="_blank"
            rel="noreferrer"
          >
            <span>{dict.footerDatasetHf}</span>
            <ArrowUpRightIcon width={12} height={12} />
          </a>
        </div>
        <div className="footer-ga">
          {dict.footerGaPrefix}
          <a href={dict.footerGaUrl} target="_blank" rel="noreferrer">
            {dict.footerGaLinkText}
          </a>
          {dict.footerGaSuffix}
        </div>
        <div className="footer-copy">© 2026 Kuretan</div>
      </footer>
    </div>
  );
}
