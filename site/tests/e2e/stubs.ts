import type { Page } from "@playwright/test";

// Before the first release the worker answers /live/* with 404 "not born yet".
export async function stubUnborn(page: Page): Promise<void> {
  await page.route("**/live/**", (route) =>
    route.fulfill({ status: 404, contentType: "application/json", body: '{"error":"not born yet"}' }),
  );
}
