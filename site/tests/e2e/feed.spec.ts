import { type ChildProcess, spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";
import { stubAlive } from "./stubs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
const PORT = 8787 + Math.floor(Math.random() * 500);
const TOKEN = "e2e-relay-token-0123456789abcdef0123456789";
let relay: ChildProcess;

test.beforeAll(async () => {
  relay = spawn(
    process.execPath,
    [path.join(ROOT, "scripts/dev-relay.mjs"), "--port", String(PORT), "--token", TOKEN],
    {
      stdio: ["ignore", "pipe", "inherit"],
    },
  );
  await new Promise<void>((resolve, reject) => {
    relay.stdout?.on("data", (d: Buffer) => {
      if (d.toString().includes("local relay on")) resolve();
    });
    relay.on("exit", () => reject(new Error("dev relay exited")));
  });
});
test.afterAll(() => {
  relay.kill();
});

test("feed trains for 3 seconds and the local relay accepts the update", async ({ page }) => {
  await stubAlive(page);
  let posted: Record<string, unknown> | null = null;
  await page.route("**/api/update", async (route) => {
    posted = JSON.parse(route.request().postData() ?? "null");
    const response = await route.fetch({ url: `http://127.0.0.1:${PORT}/api/update` });
    await route.fulfill({ response });
  });
  await page.goto("/?feedSeconds=3");
  const button = page.locator("#feed-btn");
  await expect(button).toBeEnabled();
  await expect(button).toHaveText("Feed it for 3 seconds");
  await button.click();
  await expect(page.locator("#feed-answer")).toHaveAttribute("data-status", "202", { timeout: 20_000 });
  await expect(page.locator("#feed-answer")).toHaveText('The relay answered 202: {"ok":true}');
  expect(posted).toMatchObject({ gen: 6, hemisphere: "L", sleeps: 1 });
  const sent = posted as Record<string, unknown> | null;
  expect(sent?.who).toMatch(/^[0-9a-f]{32}$/);
  expect(sent?.steps).toBeGreaterThan(0);
  const queued = await (
    await fetch(`http://127.0.0.1:${PORT}/api/updates`, { headers: { authorization: `Bearer ${TOKEN}` } })
  ).json();
  expect(queued.length).toBe(1);
  expect(JSON.parse(queued[0].body)).toEqual(posted);
});

test("nothing is downloaded for feeding before the click", async ({ page }) => {
  const seen: string[] = [];
  page.on("request", (r) => seen.push(new URL(r.url()).pathname));
  await stubAlive(page);
  await page.goto("/?feedSeconds=3");
  await expect(page.locator("#feed-btn")).toBeEnabled();
  expect(seen).not.toContain("/live/lesson.txt");
  expect(seen).not.toContain("/api/update");
});

test("the feed button is disabled in warm-up", async ({ page }) => {
  await stubAlive(page, "status-warmup.json");
  await page.goto("/");
  await expect(page.locator('[data-stat="gen"]')).toHaveText("6");
  await expect(page.locator("#feed-btn")).toBeDisabled();
  await expect(page.locator("#feed-why")).toContainText("Warm-up");
});

test("the feed button stays open while paused, with a note that updates wait", async ({ page }) => {
  await stubAlive(page, "status-paused.json");
  await page.goto("/");
  await expect(page.locator('[data-stat="gen"]')).toHaveText("6");
  await expect(page.locator("#feed-btn")).toBeEnabled();
  await expect(page.locator("#feed-why")).toContainText("still feed");
  await expect(page.locator("#feed-why")).toContainText("Paused");
  await expect(page.locator("#paused")).toBeVisible();
});
