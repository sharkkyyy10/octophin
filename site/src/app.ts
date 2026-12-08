import * as B from "../../brain/brain.js";
import { type ChartHandle, type Marker, makeChart, type Series } from "./chart";
import {
  eventX,
  type Gate,
  type Lesson,
  type LineageEvent,
  parseCurriculum,
  parseGates,
  parseLineage,
  parseStatus,
  type Status,
} from "./data";
import { el, setText } from "./dom";
import { mountFeed } from "./feed";
import { latestRows } from "./lineage";
import { mark } from "./mark";
import { renderStatic } from "./static";

const LESSON_COLORS = ["#9DB4D1", "#5EF2D6", "#FF8FD8", "#8FB8FF", "#FFD37A", "#B59CFF"];

async function getJson(url: string): Promise<unknown | null> {
  try {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

async function getCreature(): Promise<B.Creature | null> {
  try {
    const res = await fetch("/live/creature.bin", { cache: "no-store" });
    if (!res.ok) return null;
    const buf = await res.arrayBuffer();
    if (buf.byteLength > 64 * 1024 * 1024) return null;
    return B.deserializeCreature(new Uint8Array(buf));
  } catch {
    return null;
  }
}

function stat(label: string, key: string): HTMLElement {
  return el("div", { class: "stat" }, [el("dt", {}, [label]), el("dd", { "data-stat": key }, ["…"])]);
}

function section(id: string, title: string, children: (Node | string)[]): HTMLElement {
  return el("section", { id, "aria-labelledby": `${id}-h` }, [
    el("h2", { id: `${id}-h` }, [title]),
    ...children,
  ]);
}

function chartBlock(id: string, label: string, note: string): { wrap: HTMLElement; chart: ChartHandle } {
  const canvas = el("canvas", {
    id,
    class: "chart",
    role: "img",
    tabindex: "0",
    "aria-label": label,
    "aria-describedby": `${id}-readout`,
  });
  const readout = el("p", { class: "readout", id: `${id}-readout`, "aria-live": "polite" });
  const legend = el("ul", { class: "legend", id: `${id}-legend` });
  const wrap = el("figure", { class: "figure" }, [
    canvas,
    legend,
    readout,
    el("figcaption", { class: "note" }, [note]),
  ]);
  return { wrap, chart: makeChart(canvas, readout) };
}

function setLegend(id: string, items: { label: string; color: string }[]): void {
  const ul = document.getElementById(`${id}-legend`);
  if (!ul) return;
  ul.replaceChildren(
    ...items.map((i) =>
      el("li", {}, [el("span", { class: "swatch", style: `background:${i.color}` }), i.label]),
    ),
  );
}

export function growthSpec(events: LineageEvent[]): { series: Series[]; markers: Marker[] } {
  const scored = events.filter((e) => e.fitness && e.report);
  const A: Series = { label: "exam A", color: "#5EF2D6", xs: [], ys: [] };
  const Bs: Series = { label: "exam B", color: "#FF8FD8", xs: [], ys: [], dash: [6, 4] };
  for (const e of scored) {
    A.xs.push(eventX(e));
    A.ys.push(e.fitness?.mean ?? Number.NaN);
    Bs.xs.push(eventX(e));
    Bs.ys.push(e.report?.mean ?? Number.NaN);
  }
  const markers: Marker[] = [];
  for (const e of events) {
    if (e.event === "grew") markers.push({ x: eventX(e), label: "grew", color: "#5EF2D6", shape: "dot" });
    if (e.event === "sleep") markers.push({ x: eventX(e), label: "slept", color: "#8FB8FF", shape: "ring" });
    if (e.event === "stillborn")
      markers.push({ x: eventX(e), label: "stillborn", color: "#9DB4D1", shape: "cross" });
    if (e.event === "new-stage")
      markers.push({ x: e.gen, label: "new lesson", color: "#FFD37A", shape: "line" });
  }
  return { series: [A, Bs], markers };
}

export function forgettingSpec(events: LineageEvent[], lessons: string[]): Series[] {
  const series: Series[] = [];
  const scored = events.filter((e) => e.report && e.report.perStage.length > 0);
  for (let s = 0; s < lessons.length; s++) {
    const xs: number[] = [];
    const ys: number[] = [];
    for (const e of scored) {
      const v = e.report?.perStage[s];
      if (typeof v === "number" && Number.isFinite(v)) {
        xs.push(eventX(e));
        ys.push(v);
      }
    }
    if (xs.length)
      series.push({ label: lessons[s] ?? `lesson ${s}`, color: LESSON_COLORS[s % 6] ?? "#fff", xs, ys });
  }
  return series;
}

function renderStatus(s: Status): void {
  setText(document.querySelector('[data-stat="gen"]'), String(s.gen));
  setText(document.querySelector('[data-stat="examB"]'), s.examB === null ? "not yet" : s.examB.toFixed(3));
  setText(document.querySelector('[data-stat="arms"]'), String(s.arms));
  setText(document.querySelector('[data-stat="params"]'), s.params.toLocaleString("en-US"));
  setText(document.querySelector('[data-stat="lesson"]'), s.stageName);
  setText(document.querySelector('[data-stat="awake"]'), s.awake === "L" ? "left" : "right");
  setText(document.querySelector('[data-stat="sleeps"]'), String(s.sleeps));
}

function renderHemispheres(s: Status | null, c: B.Creature | null): void {
  for (const side of ["L", "R"] as const) {
    const card = document.getElementById(`hemi-${side}`);
    if (!card) continue;
    const brain = c?.hemis[side];
    const awake = s?.awake === side;
    card.dataset.awake = String(awake);
    setText(
      card.querySelector(".hemi-state"),
      s ? (awake ? "awake: learning by day" : "asleep: consolidating") : "unborn",
    );
    setText(
      card.querySelector(".hemi-arms"),
      brain
        ? `${brain.cfg.A} arms · ${brain.params.length.toLocaleString("en-US")} parameters`
        : "no arms yet",
    );
  }
}

function renderLineage(events: LineageEvent[]): void {
  const list = document.getElementById("lineage-list");
  if (!list) return;
  const rows = latestRows(events, 40);
  if (rows.length === 0) {
    list.replaceChildren(el("li", { class: "muted" }, ["No generations yet."]));
    return;
  }
  list.replaceChildren(
    ...rows.map((r) => {
      const li = el("li", { class: `ev ev-${r.kind}` }, [
        el("strong", {}, [r.title]),
        el("span", { class: "detail" }, [r.detail]),
      ]);
      if (r.sample) {
        li.append(
          el("details", {}, [el("summary", {}, ["sample text"]), el("pre", { class: "sample" }, [r.sample])]),
        );
      }
      return li;
    }),
  );
}

function renderGates(gates: Gate[]): void {
  const body = document.getElementById("gates-body");
  if (!body) return;
  body.replaceChildren(
    ...gates.map((g) =>
      el("tr", {}, [
        el("th", { scope: "row" }, [`${g.phase}. ${g.name}`]),
        el("td", {}, [g.measure]),
        el("td", {}, [g.threshold]),
        el("td", { class: "num" }, [g.latest === null ? "—" : String(g.latest)]),
        el("td", {}, [el("span", { class: `badge badge-${g.status}` }, [g.status])]),
      ]),
    ),
  );
}

function renderCurriculum(lessons: Lesson[]): void {
  const ul = document.getElementById("curriculum-list");
  if (!ul) return;
  ul.replaceChildren(
    ...lessons.map((l) =>
      el("li", {}, [
        el("strong", {}, [l.name]),
        ` · ${l.chars.toLocaleString("en-US")} characters · ${l.source}${l.warmup ? " · warm-up" : ""}`,
      ]),
    ),
  );
}

function speakBlock(getCreatureNow: () => B.Creature | null, getStatus: () => Status | null): HTMLElement {
  const input = el("input", {
    id: "prompt",
    type: "text",
    value: "The ",
    maxlength: "200",
    autocomplete: "off",
  });
  const button = el("button", { type: "button", id: "speak-btn" }, ["Let it speak"]);
  const out = el("pre", { id: "speak-out", class: "speech", "aria-live": "polite" });
  const form = el("form", { class: "row", id: "speak-form" }, [
    el("label", { for: "prompt" }, ["Prompt"]),
    input,
    button,
  ]);
  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const c = getCreatureNow();
    const s = getStatus();
    if (!c || !s) {
      out.textContent = "Not born yet: there is nobody to speak.";
      return;
    }
    const brain = c.hemis[s.awake];
    if (!brain) return;
    const prompt = input.value;
    const text = B.generate(brain, prompt, 280, 0.75, Math.random);
    out.replaceChildren(el("span", { class: "prompt-echo" }, [prompt]), document.createTextNode(text));
    out.dataset.generated = String(text.length);
  });
  button.addEventListener("click", () => form.requestSubmit());
  button.type = "button";
  return el("div", {}, [
    el("p", {}, [
      "The awake hemisphere writes 280 characters at temperature 0.75, right here in your browser. It is a tiny character model: expect patterns, not sense.",
    ]),
    form,
    out,
  ]);
}

export async function mount(root: HTMLElement): Promise<void> {
  let status: Status | null = null;
  let creature: B.Creature | null = null;

  const growth = chartBlock(
    "growth-chart",
    "Exam A and exam B in bits per character over generations",
    "Source: lineage.json from the latest GitHub Release. Bits per character, lower is smarter. Markers: dot = grew an arm, ring = slept, cross = stillborn, dashed line = new lesson.",
  );
  const forgetting = chartBlock(
    "forgetting-chart",
    "Each lesson's exam B score over generations",
    "Source: lineage.json (exam B per lesson). Bits per character, lower is smarter. A line that climbs after its lesson ends is forgetting.",
  );

  const nav = el("nav", { "aria-label": "Sections" }, [
    el(
      "ul",
      {},
      [
        ["growth", "Growth"],
        ["hemispheres", "Hemispheres"],
        ["speak", "Speak"],
        ["feed", "Feed it"],
        ["lineage", "Lineage"],
        ["scorecard", "Scorecard"],
        ["how", "How it works"],
      ].map(([id, label]) => el("li", {}, [el("a", { href: `#${id}` }, [label ?? ""])])),
    ),
  ]);

  const main = el("main", { id: "main" }, [
    el("section", { class: "hero", id: "hero", "aria-labelledby": "hero-h" }, [
      el("div", { class: "hero-mark" }, [mark()]),
      el("div", { class: "hero-text" }, [
        el("h1", { id: "hero-h" }, ["Octophin"]),
        el("p", { class: "mission" }, [
          "A small, living, open mind with octopus arms and dolphin sleep. Our mission: an open, crowd-grown creature that keeps learning without forgetting, as a measurable step toward general intelligence. No guarantees: every step has a pass/fail gate.",
        ]),
        el("p", { class: "unborn", id: "paused", hidden: "" }, [
          "Paused: the creature stopped itself after a surprise. A person will review it before it grows again.",
        ]),
        el("p", { class: "unborn", id: "unborn", hidden: "" }, [
          "Not born yet: the first day cycle will bring it to life.",
        ]),
        el("dl", { class: "stats", id: "stats" }, [
          stat("generation", "gen"),
          stat("exam B, bits/char", "examB"),
          stat("arms", "arms"),
          stat("parameters", "params"),
          stat("lesson", "lesson"),
          stat("awake hemisphere", "awake"),
          stat("nights slept", "sleeps"),
        ]),
      ]),
    ]),
    nav,
    section("growth", "Growth", [growth.wrap, el("h3", {}, ["Forgetting"]), forgetting.wrap]),
    section("hemispheres", "Hemispheres", [
      el("p", {}, [
        "Like a dolphin, the creature sleeps one half at a time. The awake half evolves by day; at night the other half replays every lesson so far while copying the awake one, then they may swap.",
      ]),
      el("div", { class: "hemis" }, [
        el("article", { class: "card hemi", id: "hemi-L" }, [
          el("h3", {}, ["Left hemisphere"]),
          el("p", { class: "hemi-state" }, ["…"]),
          el("p", { class: "hemi-arms" }, ["…"]),
        ]),
        el("article", { class: "card hemi", id: "hemi-R" }, [
          el("h3", {}, ["Right hemisphere"]),
          el("p", { class: "hemi-state" }, ["…"]),
          el("p", { class: "hemi-arms" }, ["…"]),
        ]),
      ]),
    ]),
    section("speak", "Let it speak", [
      speakBlock(
        () => creature,
        () => status,
      ),
    ]),
    section("feed", "Feed the creature", [
      mountFeed(
        () => status,
        () => creature,
      ),
    ]),
    section("lineage", "Lineage", [
      el("p", {}, ["The last 40 events, newest first. Failures are part of the record."]),
      el("ol", { class: "lineage", id: "lineage-list" }),
    ]),
    section("scorecard", "Scorecard", [
      el("p", {}, [
        "Six gates toward general intelligence. Each is a pre-registered experiment against a control; a failed gate is a published result, not a broken build.",
      ]),
      el("div", { class: "table-wrap" }, [
        el("table", { class: "gates" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", { scope: "col" }, ["Gate"]),
              el("th", { scope: "col" }, ["Measure"]),
              el("th", { scope: "col" }, ["Pass when"]),
              el("th", { scope: "col" }, ["Latest"]),
              el("th", { scope: "col" }, ["Status"]),
            ]),
          ]),
          el("tbody", { id: "gates-body" }),
        ]),
      ]),
      el("p", { class: "note" }, [
        "Source: results/gates.json, committed after each reviewed experiment run.",
      ]),
    ]),
    ...renderStatic(),
  ]);
  root.append(main);

  // Ask whether it is born first: /live/* answers 404 until the first release.
  const [rawBorn, rawGates, rawCurriculum] = await Promise.all([
    getJson("/api/status"),
    getJson("/data/gates.json"),
    getJson("/data/curriculum.json"),
  ]);
  const born = typeof rawBorn === "object" && rawBorn !== null && "born" in rawBorn && rawBorn.born === true;
  const rawStatus = born && "status" in rawBorn ? rawBorn.status : null;
  const rawLineage = born ? await getJson("/live/lineage.json") : null;
  status = parseStatus(rawStatus);
  const events = parseLineage(rawLineage);
  renderGates(parseGates(rawGates));
  const lessons = parseCurriculum(rawCurriculum);
  renderCurriculum(lessons);

  if (!status) {
    document.getElementById("unborn")?.removeAttribute("hidden");
    document.getElementById("stats")?.setAttribute("hidden", "");
    document.body.dataset.state = "unborn";
  } else {
    renderStatus(status);
    document.body.dataset.state = status.paused ? "paused" : "alive";
    if (status.paused) document.getElementById("paused")?.removeAttribute("hidden");
  }
  renderLineage(events);
  const g = growthSpec(events);
  growth.chart.draw({ xLabel: "generation", yLabel: "bits per character (lower is smarter)", ...g });
  setLegend("growth-chart", g.series);
  const names = status?.stages.map((s) => s.name) ?? lessons.map((l) => l.name);
  const f = forgettingSpec(events, names);
  forgetting.chart.draw({ xLabel: "generation", yLabel: "exam B, bits per character", series: f });
  setLegend("forgetting-chart", f);
  renderHemispheres(status, null);
  document.dispatchEvent(new CustomEvent("octophin:status"));

  if (status) {
    creature = await getCreature();
    renderHemispheres(status, creature);
    document.body.dataset.creature = creature ? "loaded" : "missing";
    document.dispatchEvent(new CustomEvent("octophin:status"));
  }
}
