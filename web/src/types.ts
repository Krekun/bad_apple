export interface SiteMeta {
  fps: number;
  total_frames: number;
  placement_frames: number;
  main_duration_sec: number;
  outro_duration_sec: number;
  unique_areas: number;
  pref_count: number;
  mean_iou: number;
  median_iou: number;
  unique_total_pop: number;
  frame_total_pop: number;
  zero_pop_unique_count: number;
  enclave_unique_count: number;
  enclave_frame_count: number;
}

export interface PrefectureStat {
  code: string;
  name_ja: string;
  name_en: string;
  frames: number;
  unique_areas: number;
}

/** [start_sec, end_sec, best_iou, start_frame] */
export type AreaRun = [number, number, number, number];

export interface PostalArea {
  id: number;
  c: string;
  cf: string;
  p: string;
  w: string;
  t: string;
  lon: number;
  lat: number;
  b?: [number, number, number, number];
  a: number;
  pop: number | null;
  dens: number | null;
  parts: number;
  cnt: number;
  avg_iou: number;
  first_sec: number;
  svg: string;
  runs: AreaRun[];
}

/** [start_sec, end_sec, area_id, best_iou, angle_deg, width_m, fg_color, start_frame] */
export type TimelineSegment = [number, number, number, number, number, number, number, number];

export interface MvpEntry {
  area_id: number;
  frames: number;
  duration_sec: number;
  peak_sec: number;
  peak_frame: number;
}

export interface BestIouEntry {
  area_id: number;
  iou: number;
  pts_sec: number;
  frame_idx: number;
}

export interface SiteRankings {
  mvp: MvpEntry[];
  best_iou: BestIouEntry[];
  zero_pop: number[];
  extremes: {
    max_pop?: { area_id: number; pts_sec: number };
    max_density?: { area_id: number; pts_sec: number };
    min_area?: { area_id: number; pts_sec: number };
    max_area?: { area_id: number; pts_sec: number };
    min_width?: { area_id: number; width_m: number; pts_sec: number };
    max_width?: { area_id: number; width_m: number; pts_sec: number };
    max_parts?: { area_id: number; parts: number; pts_sec: number };
    rarest_pref?: { pref_code: string; area_id: number; pts_sec: number };
  };
}

export interface SiteData {
  meta: SiteMeta;
  prefectures: PrefectureStat[];
  areas: PostalArea[];
  timeline: TimelineSegment[];
  rankings: SiteRankings;
}

export interface JapanMapData {
  width: number;
  height: number;
  /** [x, y, prefIndex0to46] */
  cells: [number, number, number][];
}

/** [postal_code, pref_code, ward_name, postal_town, lon, lat, pop_int] */
export type ZipShardItem = [string, string, string, string, number, number, number | null];
