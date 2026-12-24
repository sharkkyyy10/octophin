// Turns lineage events into short, human lines for the lineage list.
import type { LineageEvent } from "./data";

export interface LineageRow {
  title: string;
  detail: string;
  kind: LineageEvent["event"];
  sample: string | null;
}

const bpc = (v: number | null | undefined): string => (typeof v === "number" ? v.toFixed(3) : "?");

export function describe(e: LineageEvent): LineageRow {
  const lesson = e.stageName;
  switch (e.event) {
    case "grew":
    case "evolved": {
      const verb = e.event === "grew" ? "grew a new arm" : "evolved";
      return {
        kind: e.event,
        title: `Generation ${e.gen}: ${verb}`,
        detail: `${lesson} · exam B ${bpc(e.parentReport)} → ${bpc(e.report?.mean)} bits/char · ${e.arms ?? "?"} arms${e.merge ? ` · ${e.merge}` : ""}`,
        sample: e.sample,
      };
    }
    case "stillborn":
      return {
        kind: e.event,
        title: `Generation ${e.gen}: stillborn`,
        detail: `${lesson} · no mutant beat its parent (exam B stays ${bpc(e.report?.mean)} bits/char)${e.merge ? ` · ${e.merge}` : ""}`,
        sample: e.sample,
      };
    case "sleep":
      return {
        kind: e.event,
        title: `Night after generation ${e.gen}: slept (${e.outcome ?? "?"})`,
        detail: `${lesson} · awake exam B ${bpc(e.report?.mean)} bits/char${e.merge ? ` · ${e.merge}` : ""}`,
        sample: e.sample,
      };
    case "paused":
      return {
        kind: e.event,
        title: `Generation ${e.gen}: paused itself`,
        detail: `surprise: ${e.reason ?? "?"} · waiting for a person to review and resume`,
        sample: null,
      };
    case "resumed":
      return {
        kind: e.event,
        title: `Generation ${e.gen}: resumed by a person`,
        detail: `after ${e.reason ?? "?"}`,
        sample: null,
      };
    case "genome":
      return {
        kind: e.event,
        title: `Night after generation ${e.gen}: the genome species evolved`,
        detail: `${lesson} · best evolved architecture exam B ${bpc(e.genomeExamB)} bits/char`,
        sample: null,
      };
    case "new-stage":
      return {
        kind: e.event,
        title: `Generation ${e.gen}: new lesson`,
        detail: `moved on to ${lesson}`,
        sample: null,
      };
  }
}

// Newest first, at most `limit` events.
export function latestRows(events: LineageEvent[], limit = 40): LineageRow[] {
  return events.slice(-limit).reverse().map(describe);
}
