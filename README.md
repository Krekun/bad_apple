# Bad Apple!! × Japanese Postal Codes

Recreating *Bad Apple!!* using real Japanese postal-code polygons (`1 frame = 1 postal area`, no mirroring, `15 fps`), along with a bilingual (`JA / EN`) web player, postal/place search, nearest-town lookup across `108,732` postal areas, and a 47-prefecture heatmap.

## Repository Layout

- `src/bad_apple_postal/` — Python matching, rendering, HUD/outro pipeline, and static dataset exporter (`export-web-data`)
- `web/` — React + TypeScript + Vite frontend and Hono + Cloudflare Workers + D1 backend
- `tests/` — Python test suite (`pytest`)

## Web Development (`web/`)

```bash
cd web
pnpm install
pnpm run cf-typegen
pnpm run db:migrate:local
pnpm run dev
```

Build and deploy to Cloudflare Workers:

```bash
cd web
pnpm run typecheck
pnpm run lint
pnpm run test
pnpm run build
pnpm exec wrangler deploy
```

## Data Sources & Credits

- Japanese postal-code polygon geometry & 2020 population estimates derived from e-Stat Census / Ministry of Internal Affairs and Communications & Japan Post datasets
- Satellite / aerial tiles: Geospatial Information Authority of Japan (国土地理院 `seamlessphoto`)
