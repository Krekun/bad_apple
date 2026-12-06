"""Low-dependency standalone Japanese postal code lookup backed by SQLite.

Runtime dependency: Python standard library only (sqlite3, dataclasses, pathlib).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PREF_NAMES: dict[str, str] = {
    "01": "北海道",
    "02": "青森県",
    "03": "岩手県",
    "04": "宮城県",
    "05": "秋田県",
    "06": "山形県",
    "07": "福島県",
    "08": "茨城県",
    "09": "栃木県",
    "10": "群馬県",
    "11": "埼玉県",
    "12": "千葉県",
    "13": "東京都",
    "14": "神奈川県",
    "15": "新潟県",
    "16": "富山県",
    "17": "石川県",
    "18": "福井県",
    "19": "山梨県",
    "20": "長野県",
    "21": "岐阜県",
    "22": "静岡県",
    "23": "愛知県",
    "24": "三重県",
    "25": "滋賀県",
    "26": "京都府",
    "27": "大阪府",
    "28": "兵庫県",
    "29": "奈良県",
    "30": "和歌山県",
    "31": "鳥取県",
    "32": "島根県",
    "33": "岡山県",
    "34": "広島県",
    "35": "山口県",
    "36": "徳島県",
    "37": "香川県",
    "38": "愛媛県",
    "39": "高知県",
    "40": "福岡県",
    "41": "佐賀県",
    "42": "長崎県",
    "43": "熊本県",
    "44": "大分県",
    "45": "宮崎県",
    "46": "鹿児島県",
    "47": "沖縄県",
}

PREF_NAMES_EN: dict[str, str] = {
    "01": "Hokkaido",
    "02": "Aomori Pref.",
    "03": "Iwate Pref.",
    "04": "Miyagi Pref.",
    "05": "Akita Pref.",
    "06": "Yamagata Pref.",
    "07": "Fukushima Pref.",
    "08": "Ibaraki Pref.",
    "09": "Tochigi Pref.",
    "10": "Gunma Pref.",
    "11": "Saitama Pref.",
    "12": "Chiba Pref.",
    "13": "Tokyo",
    "14": "Kanagawa Pref.",
    "15": "Niigata Pref.",
    "16": "Toyama Pref.",
    "17": "Ishikawa Pref.",
    "18": "Fukui Pref.",
    "19": "Yamanashi Pref.",
    "20": "Nagano Pref.",
    "21": "Gifu Pref.",
    "22": "Shizuoka Pref.",
    "23": "Aichi Pref.",
    "24": "Mie Pref.",
    "25": "Shiga Pref.",
    "26": "Kyoto Pref.",
    "27": "Osaka Pref.",
    "28": "Hyogo Pref.",
    "29": "Nara Pref.",
    "30": "Wakayama Pref.",
    "31": "Tottori Pref.",
    "32": "Shimane Pref.",
    "33": "Okayama Pref.",
    "34": "Hiroshima Pref.",
    "35": "Yamaguchi Pref.",
    "36": "Tokushima Pref.",
    "37": "Kagawa Pref.",
    "38": "Ehime Pref.",
    "39": "Kochi Pref.",
    "40": "Fukuoka Pref.",
    "41": "Saga Pref.",
    "42": "Nagasaki Pref.",
    "43": "Kumamoto Pref.",
    "44": "Oita Pref.",
    "45": "Miyazaki Pref.",
    "46": "Kagoshima Pref.",
    "47": "Okinawa Pref.",
}


def normalize_postal_code(code: str) -> str:
    """Strip hyphens/spaces/symbols from a postal code string."""
    return code.strip().replace("〒", "").replace("-", "").replace("ー", "").replace(" ", "")


def format_postal_code(code: str) -> str:
    """Format 7-digit postal code as XXX-XXXX."""
    clean = normalize_postal_code(code)
    if len(clean) == 7 and clean.isdigit():
        return f"{clean[:3]}-{clean[3:]}"
    return clean


def clean_postal_town(town: str) -> str:
    """Strip placeholder '以下に掲載がない場合' from Japanese postal town names."""
    if "以下に掲載がない場合" not in town:
        return town.strip()
    cleaned = town.replace("以下に掲載がない場合", "").strip()
    return cleaned if cleaned else "（その他地域）"


@dataclass(frozen=True, slots=True)
class PostalInfo:
    """Normalized metadata for one postal polygon area."""

    area_id: int
    postal_code: str
    pref_code: str
    pref_name: str
    municipality_code: str
    ward_name: str
    postal_town: str
    origin_lon: float
    origin_lat: float
    area_m2: float
    population_est: float | None = None
    households_est: float | None = None
    population_density_km2: float | None = None

    @property
    def pref_name_en(self) -> str:
        return PREF_NAMES_EN.get(self.pref_code, self.pref_code)

    @property
    def postal_code_fmt(self) -> str:
        return format_postal_code(self.postal_code)

    @property
    def short_address(self) -> str:
        return f"{self.pref_name}{self.ward_name}"

    @property
    def full_address(self) -> str:
        return f"{self.pref_name}{self.ward_name}{self.postal_town}"

    @property
    def display_town(self) -> str:
        return clean_postal_town(self.postal_town)

    @property
    def display_address(self) -> str:
        return f"{self.pref_name}{self.ward_name}{self.display_town}"

    @property
    def area_km2(self) -> float:
        return self.area_m2 / 1_000_000.0

    @property
    def google_maps_url(self) -> str:
        return f"https://www.google.com/maps?q={self.origin_lat:.6f},{self.origin_lon:.6f}"

    @property
    def gsi_maps_url(self) -> str:
        return (
            f"https://maps.gsi.go.jp/#15/{self.origin_lat:.6f}/{self.origin_lon:.6f}"
            "/&base=seamlessphoto"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "area_id": self.area_id,
            "postal_code": self.postal_code,
            "postal_code_fmt": self.postal_code_fmt,
            "pref_code": self.pref_code,
            "pref_name": self.pref_name,
            "municipality_code": self.municipality_code,
            "ward_name": self.ward_name,
            "postal_town": self.postal_town,
            "short_address": self.short_address,
            "full_address": self.full_address,
            "origin_lon": round(self.origin_lon, 6),
            "origin_lat": round(self.origin_lat, 6),
            "area_m2": self.area_m2,
            "area_km2": round(self.area_km2, 3),
            "population_est": self.population_est,
            "households_est": self.households_est,
            "population_density_km2": self.population_density_km2,
            "pref_name_en": self.pref_name_en,
            "google_maps_url": self.google_maps_url,
            "gsi_maps_url": self.gsi_maps_url,
        }


class PostalLookup:
    """Fast stdlib-only SQLite lookup for Japanese postal code metadata."""

    _BASE_SELECT_COLS = (
        "area_id, postal_code, pref_code, pref_name, municipality_code, "
        "ward_name, postal_town, origin_lon, origin_lat, area_m2"
    )
    _POP_SELECT_COLS = (
        _BASE_SELECT_COLS + ", population_est, households_est, population_density_km2"
    )

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Postal lookup database not found: {self.db_path}")
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        cols = {str(r[1]) for r in self._conn.execute("PRAGMA table_info(postal_areas)").fetchall()}
        self._has_pop_cols = {
            "population_est",
            "households_est",
            "population_density_km2",
        }.issubset(cols)
        self._SELECT_COLS = self._POP_SELECT_COLS if self._has_pop_cols else self._BASE_SELECT_COLS

    def close(self) -> None:
        self._conn.close()

    def _row_to_info(self, row: tuple[Any, ...]) -> PostalInfo:
        pop = float(row[10]) if self._has_pop_cols and row[10] is not None else None
        hh = float(row[11]) if self._has_pop_cols and row[11] is not None else None
        dens = float(row[12]) if self._has_pop_cols and row[12] is not None else None
        return PostalInfo(
            area_id=int(row[0]),
            postal_code=str(row[1]),
            pref_code=str(row[2]),
            pref_name=str(row[3]),
            municipality_code=str(row[4]),
            ward_name=str(row[5]),
            postal_town=str(row[6]),
            origin_lon=float(row[7]),
            origin_lat=float(row[8]),
            area_m2=float(row[9]),
            population_est=pop,
            households_est=hh,
            population_density_km2=dens,
        )

    def lookup(self, postal_code: str) -> PostalInfo | None:
        """Look up the first matching area by postal code (with or without hyphen)."""
        clean = normalize_postal_code(postal_code)
        row = self._conn.execute(
            f"SELECT {self._SELECT_COLS} FROM postal_areas WHERE postal_code = ? LIMIT 1",
            (clean,),
        ).fetchone()
        return self._row_to_info(row) if row is not None else None

    def lookup_all(self, postal_code: str) -> list[PostalInfo]:
        """Look up all areas sharing a postal code."""
        clean = normalize_postal_code(postal_code)
        rows = self._conn.execute(
            f"SELECT {self._SELECT_COLS} FROM postal_areas WHERE postal_code = ? ORDER BY area_id",
            (clean,),
        ).fetchall()
        return [self._row_to_info(r) for r in rows]

    def lookup_area_id(self, area_id: int) -> PostalInfo | None:
        """Look up a single area by stable area_id."""
        row = self._conn.execute(
            f"SELECT {self._SELECT_COLS} FROM postal_areas WHERE area_id = ? LIMIT 1",
            (int(area_id),),
        ).fetchone()
        return self._row_to_info(row) if row is not None else None

    def search(self, query: str, limit: int = 50) -> list[PostalInfo]:
        """Substring search across postal_code, pref_name, ward_name, and postal_town."""
        q = query.strip()
        if not q:
            rows = self._conn.execute(
                f"SELECT {self._SELECT_COLS} FROM postal_areas ORDER BY area_id LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_info(r) for r in rows]

        clean_digits = normalize_postal_code(q)
        like_q = f"%{q}%"
        like_digits = f"%{clean_digits}%" if clean_digits else like_q
        rows = self._conn.execute(
            f"""
            SELECT {self._SELECT_COLS}
            FROM postal_areas
            WHERE postal_code LIKE ?
               OR pref_name LIKE ?
               OR ward_name LIKE ?
               OR postal_town LIKE ?
            ORDER BY area_id
            LIMIT ?
            """,
            (like_digits, like_q, like_q, like_q, limit),
        ).fetchall()
        return [self._row_to_info(r) for r in rows]

    def iter_centroids(self) -> list[tuple[float, float]]:
        """Return (origin_lon, origin_lat) for all rows."""
        return [
            (float(r[0]), float(r[1]))
            for r in self._conn.execute(
                "SELECT origin_lon, origin_lat FROM postal_areas"
            ).fetchall()
        ]

    def iter_centroids_with_pref(self) -> list[tuple[float, float, str]]:
        """Return (origin_lon, origin_lat, pref_code) for all rows."""
        return [
            (float(r[0]), float(r[1]), str(r[2]))
            for r in self._conn.execute(
                "SELECT origin_lon, origin_lat, pref_code FROM postal_areas"
            ).fetchall()
        ]


def _load_inaka_population(
    inaka_parquet: Path,
    expected_postal_codes: list[str],
    expected_area_ids: list[int],
) -> dict[int, tuple[float | None, float | None, float | None]]:
    """Query population columns from inaka parquet and verify row alignment against areas."""
    import duckdb

    con = duckdb.connect()
    try:
        con.execute("INSTALL spatial; LOAD spatial;")
        parquet_str = str(inaka_parquet).replace("'", "''")
        rows = con.execute(
            f"""
            SELECT
                (ROW_NUMBER() OVER () - 1)::INTEGER AS area_id,
                COALESCE(postal_code, '')::VARCHAR AS postal_code,
                population_est::DOUBLE AS population_est,
                households_est::DOUBLE AS households_est,
                population_density_km2::DOUBLE AS population_density_km2
            FROM read_parquet('{parquet_str}')
            WHERE geometry IS NOT NULL AND NOT ST_IsEmpty(geometry)
            """
        ).fetchall()
    finally:
        con.close()

    if len(rows) != len(expected_area_ids):
        raise ValueError(
            f"Row count mismatch between areas ({len(expected_area_ids)}) "
            f"and inaka parquet ({len(rows)})"
        )

    pop_by_aid: dict[int, tuple[float | None, float | None, float | None]] = {}
    for idx, (aid, pcode, pop, hh, dens) in enumerate(rows):
        if int(aid) != int(expected_area_ids[idx]) or str(pcode) != str(expected_postal_codes[idx]):
            raise ValueError(
                f"Alignment mismatch at row {idx}: expected (area_id={expected_area_ids[idx]}, "
                f"postal_code={expected_postal_codes[idx]}), "
                f"got (area_id={aid}, postal_code={pcode})"
            )
        pop_by_aid[int(aid)] = (
            float(pop) if pop is not None else None,
            float(hh) if hh is not None else None,
            float(dens) if dens is not None else None,
        )
    return pop_by_aid


def build_postal_lookup_db(
    areas_parquet: Path,
    out_sqlite: Path,
    inaka_parquet: Path | None = None,
) -> Path:
    """Build standalone SQLite lookup DB from areas.parquet, optionally joining population."""
    import pyarrow.parquet as pq

    table = pq.read_table(
        areas_parquet,
        columns=[
            "area_id",
            "postal_code",
            "pref_code",
            "municipality_code",
            "ward_name",
            "postal_town",
            "origin_lon",
            "origin_lat",
            "area_m2",
        ],
    )
    cols = table.to_pydict()
    n = len(cols["area_id"])

    pop_by_aid: dict[int, tuple[float | None, float | None, float | None]] = {}
    if inaka_parquet is not None and inaka_parquet.exists():
        pop_by_aid = _load_inaka_population(
            inaka_parquet,
            expected_postal_codes=[str(c) for c in cols["postal_code"]],
            expected_area_ids=[int(a) for a in cols["area_id"]],
        )

    out_sqlite.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_sqlite.with_suffix(".sqlite.tmp")
    tmp_path.unlink(missing_ok=True)

    conn = sqlite3.connect(str(tmp_path))
    try:
        conn.execute(
            """
            CREATE TABLE postal_areas (
                area_id INTEGER PRIMARY KEY,
                postal_code TEXT NOT NULL,
                pref_code TEXT NOT NULL,
                pref_name TEXT NOT NULL,
                municipality_code TEXT NOT NULL,
                ward_name TEXT NOT NULL,
                postal_town TEXT NOT NULL,
                origin_lon REAL NOT NULL,
                origin_lat REAL NOT NULL,
                area_m2 REAL NOT NULL,
                population_est REAL,
                households_est REAL,
                population_density_km2 REAL
            )
            """
        )
        batch = []
        for i in range(n):
            aid = int(cols["area_id"][i])
            pref_code = str(cols["pref_code"][i]).zfill(2)
            pop, hh, dens = pop_by_aid.get(aid, (None, None, None))
            batch.append(
                (
                    aid,
                    str(cols["postal_code"][i]),
                    pref_code,
                    PREF_NAMES.get(pref_code, pref_code),
                    str(cols["municipality_code"][i]),
                    str(cols["ward_name"][i]),
                    str(cols["postal_town"][i]),
                    float(cols["origin_lon"][i]),
                    float(cols["origin_lat"][i]),
                    float(cols["area_m2"][i]),
                    pop,
                    hh,
                    dens,
                )
            )
        conn.executemany(
            "INSERT INTO postal_areas VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            batch,
        )
        conn.execute("CREATE INDEX idx_postal_code ON postal_areas (postal_code)")
        conn.execute("CREATE INDEX idx_ward_name ON postal_areas (ward_name)")
        conn.commit()
    finally:
        conn.close()

    tmp_path.replace(out_sqlite)
    return out_sqlite
