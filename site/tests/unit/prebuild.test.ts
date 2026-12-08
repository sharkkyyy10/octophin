import { describe, expect, it } from "vitest";
// @ts-expect-error plain JavaScript build script without types
import { curriculumFrom, gatesFrom } from "../../scripts/prebuild.mjs";

describe("prebuild", () => {
  it("keeps only name, characters, source and warm-up flag per lesson", () => {
    const out = curriculumFrom({
      stages: [{ name: "alice", file: "alice.txt", chars: 10, sha256: "x", source: "PG #11", warmup: false }],
    });
    expect(out).toEqual({ lessons: [{ name: "alice", chars: 10, source: "PG #11", warmup: false }] });
  });
  it("refuses a gates file without a gates array", () => {
    expect(() => gatesFrom({})).toThrow();
  });
});
