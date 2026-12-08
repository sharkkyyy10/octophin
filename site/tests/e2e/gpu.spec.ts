import { expect, test } from "@playwright/test";

test.use({
  launchOptions: {
    args: [
      "--enable-unsafe-webgpu",
      "--enable-features=Vulkan",
      "--use-angle=swiftshader",
      "--use-webgpu-adapter=swiftshader",
    ],
  },
});

test("WebGPU arm kernels match the JS path to 1e-4 (skipped without an adapter)", async ({ page }) => {
  await page.goto("/gpu-check.html");
  await expect(page.locator("body")).toHaveAttribute("data-result", /.+/, { timeout: 30_000 });
  const result = await page.locator("body").getAttribute("data-result");
  test.skip(result === "no-adapter", "no WebGPU adapter in this browser");
  expect(result).toBe("match");
  expect(Number(await page.locator("body").getAttribute("data-diff"))).toBeLessThanOrEqual(1e-4);
});
