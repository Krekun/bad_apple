CREATE TABLE IF NOT EXISTS search_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    query_type TEXT NOT NULL,
    matched INTEGER NOT NULL,
    matched_area_id INTEGER,
    nearest_area_id INTEGER,
    distance_km REAL,
    lang TEXT NOT NULL DEFAULT 'ja',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_search_logs_created_at ON search_logs (created_at);
CREATE INDEX IF NOT EXISTS idx_search_logs_query_type ON search_logs (query_type);
