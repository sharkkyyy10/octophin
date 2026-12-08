export default async function globalSetup(): Promise<void> {
  // @ts-expect-error plain JavaScript fixture builder
  const { build } = await import("./fixtures.mjs");
  await build();
}
