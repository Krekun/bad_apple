export type Lang = "ja" | "en";

export function detectInitialLang(): Lang {
  if (typeof window !== "undefined") {
    const params = new URLSearchParams(window.location.search);
    const qLang = params.get("lang");
    if (qLang === "ja" || qLang === "en") {
      return qLang;
    }
    try {
      const saved = window.localStorage.getItem("bap_lang");
      if (saved === "ja" || saved === "en") {
        return saved;
      }
    } catch {
      // Ignore storage access errors
    }
    const nav = window.navigator.language.toLowerCase();
    return nav.startsWith("ja") ? "ja" : "en";
  }
  return "ja";
}

export interface Dict {
  siteTitle: string;
  tabPlayer: string;
  tabMap: string;
  searchHeading: string;
  searchPlaceholder: string;
  searchButton: string;
  searchClear: string;
  searchHint: string;
  sampleLabel: string;
  searchMissTitle: string;
  searchMissNearest: string;
  searchMissNoPref: string;
  searchNoResults: string;
  distanceAway: string;
  activeTownTitle: string;
  blankFrameNote: string;
  previewBannerTitle: string;
  previewBannerDesc: string;
  playBtn: string;
  pauseBtn: string;
  popLabel: string;
  zeroPopBadge: string;
  densLabel: string;
  areaLabel: string;
  widthLabel: string;
  iouLabel: string;
  partsLabel: string;
  appearancesLabel: string;
  aerialTitle: string;
  googleMaps: string;
  jumpToTime: string;
  mapTitle: string;
  mapSubtitle: string;
  mapLegendLow: string;
  mapLegendHigh: string;
  mapSelectPrefPrompt: string;
  mapTownsUnit: string;
  mapFramesUnit: string;
  footerDatasetLabel: string;
  footerDatasetSite: string;
  footerDatasetGithub: string;
  footerDatasetRelease: string;
  footerDatasetHf: string;
  footerGaPrefix: string;
  footerGaLinkText: string;
  footerGaSuffix: string;
  footerGaUrl: string;
}

const JA: Dict = {
  siteTitle: "Bad Apple!! × 日本の郵便番号ポリゴン",
  tabPlayer: "動画 & 検索",
  tabMap: "47都道府県",
  searchHeading: "自分の郵便番号・地元を探す",
  searchPlaceholder: "郵便番号（例: 816-0844 / 132-0025）や地名（例: 京都, 春日市）",
  searchButton: "検索",
  searchClear: "クリア",
  searchHint: "未登場の7桁郵便番号を入れても、最寄りの登場町を全国108,732件から探します。",
  sampleLabel: "試す:",
  searchMissTitle: "この郵便番号そのものは動画に未登場でした",
  searchMissNearest: "最寄りの登場町（直線距離順）",
  searchMissNoPref: "該当地域の登場町が見つかりませんでした",
  searchNoResults: "一致する町が見つかりませんでした。郵便番号7桁や都道府県名でも試せます。",
  distanceAway: "km先",
  activeTownTitle: "再生中の郵便番号エリア",
  blankFrameNote: "単色フレーム（ポリゴン配置なし）",
  previewBannerTitle: "タイムライン・プレビューモード（YouTube URL設定待ち）",
  previewBannerDesc:
    "web/src/config.ts の YOUTUBE_VIDEO_ID を設定すると、YouTube埋め込みプレイヤーと同期します。",
  playBtn: "再生",
  pauseBtn: "一時停止",
  popLabel: "人口 (2020国調)",
  zeroPopBadge: "0人 (無人エリア)",
  densLabel: "人口密度",
  areaLabel: "実面積",
  widthLabel: "画面幅",
  iouLabel: "一致度 (IoU)",
  partsLabel: "飛び地",
  appearancesLabel: "登場タイムスタンプ（クリックでジャンプ）",
  aerialTitle: "現地空中写真 (地理院)",
  googleMaps: "Google Maps",
  jumpToTime: "この秒数へ",
  mapTitle: "47都道府県 出現回数ヒートマップ",
  mapSubtitle: "地図または都道府県ボタンをクリックすると、郵便番号昇順で登場町を一覧できます。",
  mapLegendLow: "少 3f",
  mapLegendHigh: "多 280f",
  mapSelectPrefPrompt: "都道府県を選択してください",
  mapTownsUnit: "町",
  mapFramesUnit: "f",
  footerDatasetLabel: "元データ (jp-postal-polygons v2026.12)",
  footerDatasetSite: "解説・全国地図",
  footerDatasetGithub: "GitHub",
  footerDatasetRelease: "Release (v2026.12)",
  footerDatasetHf: "Hugging Face",
  footerGaPrefix:
    "本サイトではアクセス解析に Google アナリティクス（Cookie を使用）を利用しています。詳細は ",
  footerGaLinkText: "Google のポリシーと規約",
  footerGaSuffix: " をご確認ください。",
  footerGaUrl: "https://policies.google.com/technologies/partner-sites?hl=ja",
};

const EN: Dict = {
  siteTitle: "Bad Apple!! × Japanese Postal Codes",
  tabPlayer: "Player & Search",
  tabMap: "47 Prefectures",
  searchHeading: "Find Your Postal Code / Town",
  searchPlaceholder: "Postal code (e.g. 816-0844 / 132-0025) or place name (e.g. Kyoto, Kasuga)",
  searchButton: "Search",
  searchClear: "Clear",
  searchHint:
    "Even if an exact 7-digit postal code did not appear, we compute the nearest appearing town across all 108,732 areas.",
  sampleLabel: "Try:",
  searchMissTitle: "This exact postal code did not appear in the video",
  searchMissNearest: "Nearest appearing towns (by distance)",
  searchMissNoPref: "No appearing towns found in this prefecture",
  searchNoResults:
    "No matching towns found. Try a 7-digit postal code or Japanese city/prefecture.",
  distanceAway: "km away",
  activeTownTitle: "Active Postal Area",
  blankFrameNote: "Solid-color frame (no polygon placed)",
  previewBannerTitle: "Interactive Timeline Preview (Awaiting YouTube URL)",
  previewBannerDesc:
    "Set YOUTUBE_VIDEO_ID in web/src/config.ts to enable synchronized YouTube playback.",
  playBtn: "Play",
  pauseBtn: "Pause",
  popLabel: "Population (2020)",
  zeroPopBadge: "0 (Zero-Pop)",
  densLabel: "Density",
  areaLabel: "Area",
  widthLabel: "Frame Width",
  iouLabel: "IoU Match",
  partsLabel: "Parts",
  appearancesLabel: "Timestamps (click to jump)",
  aerialTitle: "GSI Aerial Tile",
  googleMaps: "Google Maps",
  jumpToTime: "Jump",
  mapTitle: "47-Prefecture Appearance Heatmap",
  mapSubtitle:
    "Click any prefecture on the map or list to inspect its appearing towns sorted by postal code.",
  mapLegendLow: "Low 3f",
  mapLegendHigh: "High 280f",
  mapSelectPrefPrompt: "Select a prefecture",
  mapTownsUnit: "towns",
  mapFramesUnit: "f",
  footerDatasetLabel: "Source Dataset (jp-postal-polygons v2026.12)",
  footerDatasetSite: "Map & Docs",
  footerDatasetGithub: "GitHub",
  footerDatasetRelease: "Release (v2026.12)",
  footerDatasetHf: "Hugging Face",
  footerGaPrefix: "This site uses Google Analytics (cookies) for traffic analytics. See ",
  footerGaLinkText: "how Google uses data from partner sites",
  footerGaSuffix: ".",
  footerGaUrl: "https://policies.google.com/technologies/partner-sites",
};

export function getDict(lang: Lang): Dict {
  return lang === "ja" ? JA : EN;
}
