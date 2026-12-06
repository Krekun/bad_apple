/**
 * Post-upload video ID configuration.
 * Paste your YouTube video ID (e.g. "dQw4w9WgXcQ" from https://youtu.be/dQw4w9WgXcQ)
 * into YOUTUBE_VIDEO_ID once uploaded, then rebuild/deploy.
 */
export const YOUTUBE_VIDEO_ID = "Oos8IUmNwLs";
export const NICONICO_VIDEO_ID = "";

export interface PioneerWork {
  creator: string;
  title: string;
  url: string;
  noteJa: string;
  noteEn: string;
}

export const PIONEERS: PioneerWork[] = [
  {
    creator: "ふかしぎれんだらー◇可視化と情報処理の実験",
    title: "Bad Apple!! but every frame is a real place on Earth (Satellite Imagery)",
    url: "https://www.youtube.com/watch?v=nw02Enk8o1I",
    noteJa: "地球上の実在衛星画像で再現",
    noteEn: "Real satellite imagery on Earth",
  },
  {
    creator: "ふかしぎれんだらー◇可視化と情報処理の実験",
    title: "Bad Apple!! but every frame is a real shadow on the Moon (Kaguya / SELENE)",
    url: "https://www.youtube.com/watch?v=oe94IDXho9g",
    noteJa: "月周回衛星かぐやの実際の月の影で再現",
    noteEn: "Real lunar shadows from Kaguya / SELENE",
  },
  {
    creator: "冷めた茶 (@sametacha)",
    title: "Bad Apple!! but every frame is real-world United States terrain (Aerial photography)",
    url: "https://www.youtube.com/@sametacha",
    noteJa: "米国の航空写真・実在地形で再現",
    noteEn: "Real-world US aerial photography",
  },
  {
    creator: "Casually Overcomplicated",
    title: "Bad Apple but drawn using countries.",
    url: "https://www.youtube.com/watch?v=UmF3dMnmPAg",
    noteJa: "国境シルエットの組み合わせで再現",
    noteEn: "Drawn using country silhouettes",
  },
  {
    creator: "Comrade Sovia",
    title: "Bad Apple!! but it's USSR Maps",
    url: "https://www.youtube.com/watch?v=Ij2zp9CB9S0",
    noteJa: "旧ソ連OSM地図断片で再現",
    noteEn: "Former USSR OpenStreetMap fragments",
  },
];
