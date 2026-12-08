import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { stubAlive, stubUnborn } from "./stubs";

test("the stats render from status.json", async ({ page }) => {
  await stubAlive(page);
  await page.goto("/");
  await expect(page.locator('[data-stat="gen"]')).toHaveText("6");
  await expect(page.locator('[data-stat="examB"]')).toHaveText("2.820");
  await expect(page.locator('[data-stat="arms"]')).toHaveText("3");
  await expect(page.locator('[data-stat="lesson"]')).toHaveText("alice");
  await expect(page.locator('[data-stat="awake"]')).toHaveText("left");
  await expect(page.locator('[data-stat="sleeps"]')).toHaveText("1");
  await expect(page.locator("#unborn")).toBeHidden();
});

test("the growth and forgetting charts draw and respond to the pointer", async ({ page }) => {
  await stubAlive(page);
  await page.goto("/");
  const growth = page.locator("#growth-chart");
  await expect(growth).toHaveAttribute("data-drawn", /^[1-9]\d*$/);
  await expect(page.locator("#forgetting-chart")).toHaveAttribute("data-drawn", /^[1-9]\d*$/);
  await growth.scrollIntoViewIfNeeded();
  const box = await growth.boundingBox();
  if (!box) throw new Error("no chart box");
  await growth.hover({ position: { x: box.width - 30, y: box.height / 2 } });
  await expect(page.locator("#growth-chart-readout")).toContainText("exam A");
  const nonBlank = await growth.evaluate((c) => {
    const canvas = c as HTMLCanvasElement;
    const d = canvas.getContext("2d")?.getImageData(0, 0, canvas.width, canvas.height).data;
    let n = 0;
    if (d) for (let i = 3; i < d.length; i += 4) if ((d[i] ?? 0) > 0) n++;
    return n;
  });
  expect(nonBlank).toBeGreaterThan(500);
});

test("speak produces 280 new characters", async ({ page }) => {
  await stubAlive(page);
  await page.goto("/");
  await expect(page.locator("body")).toHaveAttribute("data-creature", "loaded");
  await page.fill("#prompt", "Alice ");
  await page.click("#speak-btn");
  const out = page.locator("#speak-out");
  await expect(out).toHaveAttribute("data-generated", "280");
  const text = (await out.textContent()) ?? "";
  expect(text.startsWith("Alice ")).toBe(true);
  expect(text.length).toBe("Alice ".length + 280);
});

test("hemisphere cards show which half is awake", async ({ page }) => {
  await stubAlive(page);
  await page.goto("/");
  await expect(page.locator("#hemi-L")).toHaveAttribute("data-awake", "true");
  await expect(page.locator("#hemi-R")).toHaveAttribute("data-awake", "false");
  await expect(page.locator("#hemi-R .hemi-arms")).toContainText("3 arms");
});

test("lineage strings with markup render as text", async ({ page }) => {
  let dialogs = 0;
  page.on("dialog", (d) => {
    dialogs++;
    void d.dismiss();
  });
  await stubAlive(page);
  await page.goto("/");
  const list = page.locator("#lineage-list");
  await expect(list.locator("li").first()).toContainText("<img src=x onerror=alert(1)>");
  expect(await list.locator("img").count()).toBe(0);
  await list.locator("details").first().locator("summary").click();
  await expect(list.locator("pre.sample").first()).toHaveText("<img src=x onerror=alert(1)>");
  expect(await page.locator("img").count()).toBe(0);
  expect(dialogs).toBe(0);
});

test("the scorecard lists six gates", async ({ page }) => {
  await stubAlive(page);
  await page.goto("/");
  await expect(page.locator("#gates-body tr")).toHaveCount(6);
});

test("the unborn state shows the message and no errors", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  await stubUnborn(page);
  await page.goto("/");
  await expect(page.locator("#unborn")).toBeVisible();
  await expect(page.locator("#unborn")).toHaveText(
    "Not born yet: the first day cycle will bring it to life.",
  );
  await page.waitForLoadState("networkidle");
  expect(errors).toEqual([]);
});

test("the page fits a 360 px wide screen", async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 360, height: 740 } });
  const page = await ctx.newPage();
  await stubAlive(page);
  await page.goto("/");
  await expect(page.locator('[data-stat="gen"]')).toHaveText("6");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  await ctx.close();
});

test("axe finds no serious or critical issues on the living dashboard", async ({ page }) => {
  await stubAlive(page);
  await page.goto("/");
  await expect(page.locator("body")).toHaveAttribute("data-creature", "loaded");
  const result = await new AxeBuilder({ page }).analyze();
  const bad = result.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(bad.map((v) => `${v.id}: ${v.help} (${v.nodes.map((n) => n.target.join(" ")).join(", ")})`)).toEqual(
    [],
  );
});
