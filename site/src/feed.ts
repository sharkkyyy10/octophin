// "Feed the creature": opt-in only. Nothing is fetched or computed until the click.
import type * as B from "../../brain/brain.js";
import type { Status } from "./data";
import { el } from "./dom";

export function feedSeconds(search: string, fallback: number): number {
  const v = Number(new URLSearchParams(search).get("feedSeconds"));
  return Number.isFinite(v) && v >= 1 && v <= 600 ? v : fallback;
}

// An anonymous random key, made on the first feed and kept in this browser only. It lets the
// relay weigh updates by their sender's track record; it is not linked to anything about you.
export function contributorKey(store: Pick<Storage, "getItem" | "setItem"> | null = safeStorage()): string {
  const fresh = () =>
    [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");
  if (!store) return fresh();
  const old = store.getItem("octophin-key");
  if (old && /^[0-9a-f]{32}$/.test(old)) return old;
  const key = fresh();
  store.setItem("octophin-key", key);
  return key;
}

function safeStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

// While paused the creature changes nothing, but feeding stays open: updates wait in the queue
// (up to three days) and are judged as soon as a person resumes it.
export function feedNote(s: Status | null): string | null {
  return s?.paused
    ? "Paused: the creature stopped itself after a surprise and waits for a person to look. You can still feed it; your update waits in the queue until it resumes."
    : null;
}

export function feedBlocked(s: Status | null): string | null {
  if (!s) return "Not born yet: there is nothing to feed.";
  if (!s.feedOpen)
    return "Warm-up: the creature is still on its seed text, which is too short to examine honestly, so feeding opens with its first book.";
  return null;
}

export function mountFeed(getStatus: () => Status | null, _creature: () => B.Creature | null): HTMLElement {
  const button = el("button", { type: "button", id: "feed-btn", disabled: "" }, ["Feed it for 60 seconds"]);
  const why = el("p", { id: "feed-why", class: "note" }, ["Checking whether it can eat…"]);
  const bar = el("progress", {
    id: "feed-progress",
    max: "100",
    value: "0",
    "aria-label": "Training progress",
  });
  const live = el("p", { id: "feed-live", "aria-live": "polite" }, [""]);
  const answer = el("pre", { id: "feed-answer", class: "speech", hidden: "" });

  const refresh = () => {
    const s = getStatus();
    const blocked = feedBlocked(s);
    const secs = feedSeconds(location.search, s?.browserSeconds ?? 60);
    button.textContent = `Feed it for ${secs} seconds`;
    if (blocked) {
      button.setAttribute("disabled", "");
      why.textContent = blocked;
    } else if (!button.dataset.running) {
      button.removeAttribute("disabled");
      why.textContent = feedNote(s) ?? "Ready when you are.";
    }
  };
  document.addEventListener("octophin:status", refresh);

  button.addEventListener("click", async () => {
    const s = getStatus();
    if (feedBlocked(s) || !s || button.dataset.running) return;
    const secs = feedSeconds(location.search, s.browserSeconds);
    button.dataset.running = "1";
    button.setAttribute("disabled", "");
    answer.hidden = true;
    live.textContent = "Downloading the creature and today's lesson…";
    try {
      const [cRes, lRes] = await Promise.all([fetch("/live/creature.bin"), fetch("/live/lesson.txt")]);
      if (!cRes.ok || !lRes.ok) throw new Error("could not download the creature or its lesson");
      const creature = await cRes.arrayBuffer();
      const lesson = await lRes.text();
      const worker = new Worker(new URL("./train.worker.ts", import.meta.url), { type: "module" });
      const result = await new Promise<{ update: unknown; steps: number; bpc: number }>((resolve, reject) => {
        worker.onmessage = (ev: MessageEvent) => {
          const m = ev.data as {
            type: string;
            elapsed?: number;
            bpc?: number;
            steps?: number;
            message?: string;
          };
          if (m.type === "progress") {
            bar.value = Math.min(100, ((m.elapsed ?? 0) / secs) * 100);
            live.textContent = `Learning: ${m.steps} steps, ${(m.bpc ?? 0).toFixed(3)} bits per character on the lesson`;
          } else if (m.type === "done") resolve(ev.data);
          else reject(new Error(m.message ?? "training failed"));
        };
        worker.onerror = () => reject(new Error("the training worker crashed"));
        worker.postMessage({ creature, hemisphere: s.awake, gen: s.gen, lesson, seconds: secs }, [creature]);
      });
      worker.terminate();
      bar.value = 100;
      live.textContent = `Done: ${result.steps} steps, ${result.bpc.toFixed(3)} bits per character. Sending one arm…`;
      const body = JSON.stringify({ ...(result.update as object), sleeps: s.sleeps, who: contributorKey() });
      const res = await fetch("/api/update", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body,
      });
      answer.textContent = `The relay answered ${res.status}: ${await res.text()}`;
      answer.hidden = false;
      answer.dataset.status = String(res.status);
      live.textContent = `Sent ${(body.length / 1024).toFixed(1)} KB. The next cycle merges it only if it makes the creature smarter on the secret exams.`;
    } catch (e) {
      live.textContent = `Something went wrong: ${e instanceof Error ? e.message : String(e)}`;
    } finally {
      delete button.dataset.running;
      refresh();
    }
  });

  return el("div", { class: "feed" }, [
    el("p", {}, [
      "Lend your browser for 60 seconds. Here is exactly what happens: your browser downloads the creature and today's lesson, picks one of its arms at random and trains only that arm on the lesson. Then it sends that arm's change, about 46 KB of numbers, to our relay. It sends no personal data and no cookies; it does send an anonymous random key kept in this browser, so the relay can weigh updates by their track record. The next cycle keeps your change only if it makes the creature smarter on exams it has never seen.",
    ]),
    el("p", {}, ["Nothing runs until you click."]),
    el("div", { class: "row" }, [button]),
    why,
    bar,
    live,
    answer,
  ]);
}
