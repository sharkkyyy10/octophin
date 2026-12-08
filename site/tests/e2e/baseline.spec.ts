import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { stubUnborn } from "./stubs";

test("home page loads with zero console errors and zero failed requests", async ({ page }) => {
  const errors: string[] = [];
  const failed: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("requestfailed", (r) => failed.push(r.url()));
  await stubUnborn(page);
  await page.goto("/");
  await expect(page.locator("h1")).toHaveText("Octophin");
  await page.waitForLoadState("networkidle");
  expect(errors).toEqual([]);
  expect(failed).toEqual([]);
});

test("title starts with Octophin", async ({ page }) => {
  await stubUnborn(page);
  await page.goto("/");
  expect(await page.title()).toMatch(/^Octophin/);
});

test("axe reports no serious or critical violations", async ({ page }) => {
  await stubUnborn(page);
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  const result = await new AxeBuilder({ page }).analyze();
  const bad = result.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(bad.map((v) => `${v.id}: ${v.help}`)).toEqual([]);
});

test("prefers-reduced-motion turns animation off", async ({ browser }) => {
  const ctx = await browser.newContext({ reducedMotion: "reduce" });
  const page = await ctx.newPage();
  await stubUnborn(page);
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("data-motion", "off");
  await ctx.close();
});
