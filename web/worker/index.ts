import { Hono } from "hono";
import { bodyLimit } from "hono/body-limit";
import { secureHeaders } from "hono/secure-headers";
import { validateSearchLogPayload } from "./validation";

const MAX_LOG_BODY_BYTES = 2048;

const app = new Hono<{ Bindings: Env }>();

app.use(
  "/api/*",
  secureHeaders({
    xContentTypeOptions: "nosniff",
    xFrameOptions: "DENY",
    referrerPolicy: "strict-origin-when-cross-origin",
  }),
);

app.get("/api/health", (c) => {
  return c.json({ ok: true, service: "bad-apple-postal-web" });
});

app.post(
  "/api/search-log",
  bodyLimit({
    maxSize: MAX_LOG_BODY_BYTES,
    onError: (c) => c.json({ ok: false, error: "payload_too_large" }, 413),
  }),
  async (c) => {
    const site = c.req.header("sec-fetch-site");
    const origin = c.req.header("origin");
    const requestOrigin = new URL(c.req.url).origin;
    if ((site && site !== "same-origin") || (origin && origin !== requestOrigin)) {
      return c.json({ ok: false, error: "forbidden" }, 403);
    }

    const contentType = c.req.header("content-type") ?? "";
    if (!contentType.toLowerCase().startsWith("application/json")) {
      return c.json({ ok: false, error: "unsupported_media_type" }, 415);
    }

    if (c.env.LOG_LIMITER) {
      const ip = c.req.header("cf-connecting-ip") ?? "local";
      const rate = await c.env.LOG_LIMITER.limit({ key: ip });
      if (!rate.success) {
        return c.json({ ok: false, error: "rate_limited" }, 429);
      }
    }

    let rawText: string;
    try {
      rawText = await c.req.text();
    } catch {
      return c.json({ ok: false, error: "unreadable_body" }, 400);
    }
    if (rawText.length > MAX_LOG_BODY_BYTES) {
      return c.json({ ok: false, error: "payload_too_large" }, 413);
    }

    let parsedJson: unknown;
    try {
      parsedJson = JSON.parse(rawText);
    } catch {
      return c.json({ ok: false, error: "invalid_json" }, 400);
    }

    const validated = validateSearchLogPayload(parsedJson);
    if (!validated.ok) {
      return c.json({ ok: false, error: validated.error }, 400);
    }

    const d = validated.data;
    try {
      await c.env.DB.prepare(
        `INSERT INTO search_logs
         (query, query_type, matched, matched_area_id, nearest_area_id, distance_km, lang)
         VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
        .bind(
          d.query,
          d.query_type,
          d.matched,
          d.matched_area_id,
          d.nearest_area_id,
          d.distance_km,
          d.lang,
        )
        .run();
      return c.json({ ok: true }, 201);
    } catch (err) {
      console.error(
        JSON.stringify({
          event: "search_log_error",
          message: err instanceof Error ? err.message : String(err),
        }),
      );
      return c.json({ ok: false, error: "database_error" }, 500);
    }
  },
);

export default {
  fetch: app.fetch,
  async scheduled(_controller, env) {
    await env.DB.prepare(
      "DELETE FROM search_logs WHERE created_at < datetime('now', '-90 days')",
    ).run();
  },
} satisfies ExportedHandler<Env>;
