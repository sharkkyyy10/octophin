import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Page } from "@playwright/test";

const FIXTURES = path.join(path.dirname(fileURLToPath(import.meta.url)), ".fixtures");

// Before the first release the worker answers /live/* with 404 "not born yet".
export async function stubUnborn(page: Page): Promise<void> {
  await page.route("**/api/status", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: '{"born":false}' }),
  );
  await page.route("**/live/**", (route) =>
    route.fulfill({ status: 404, contentType: "application/json", body: '{"error":"not born yet"}' }),
  );
}

const TYPES: Record<string, string> = {
  "creature.bin": "application/octet-stream",
  "lineage.json": "application/json",
  "lesson.txt": "text/plain; charset=utf-8",
  "status.json": "application/json",
};

// A living creature: every /live/* file comes from the fixtures folder.
export async function stubAlive(page: Page, statusFile = "status.json"): Promise<void> {
  await page.route("**/api/status", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        born: true,
        status: JSON.parse(fs.readFileSync(path.join(FIXTURES, statusFile), "utf8")),
      }),
    }),
  );
  await page.route("**/live/**", (route) => {
    const name = new URL(route.request().url()).pathname.slice("/live/".length);
    const type = TYPES[name];
    if (!type) return route.fulfill({ status: 404, body: "{}" });
    const file = path.join(FIXTURES, name === "status.json" ? statusFile : name);
    return route.fulfill({ status: 200, contentType: type, body: fs.readFileSync(file) });
  });
}
