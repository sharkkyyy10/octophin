// Sections whose content does not depend on the live creature.
import { el } from "./dom";

const li = (text: string) => el("li", {}, [text]);

const DIAGRAM = `visitor's browser --opt-in--> POST /api/update --> edge worker --> D1 queue (3-day TTL)
       ^                                                 |  GET /api/updates, POST /api/ack (token)
       |  GET /api/status, /live/creature.bin,           v
       |      lesson.txt, lineage.json
       +-------- edge worker <-- latest GitHub Release <-- GitHub Actions
                                  DAY x4:   fetch, merge, 3 mutants (15 min), select, release
                                  NIGHT x1: fetch, merge, sleep (25 min), release`;

export function renderStatic(): HTMLElement[] {
  return [
    el("section", { id: "how", "aria-labelledby": "how-h" }, [
      el("h2", { id: "how-h" }, ["How it works"]),
      el("p", {}, [
        "Octophin is a character-level language model made of expert networks, its arms, and a central gate that decides which arm to trust. Each arm is one contiguous slice of weights, so a browser can train and send just one arm (about 46 KB). Busy arms split into twins as it grows, without changing what it already knows.",
      ]),
      el("p", {}, [
        "Four times a day, GitHub Actions trains three mutants for 15 minutes each; only a child that is measurably smarter on secret exams survives. Once a night, the sleeping hemisphere replays every lesson while copying the awake one. Every generation is a public GitHub Release, and the release history is the lineage.",
      ]),
      el("figure", { class: "figure" }, [
        el(
          "pre",
          {
            class: "diagram",
            role: "img",
            "aria-label":
              "Architecture: browsers post arm updates to an edge worker and a D1 queue; GitHub Actions collects them, evolves and sleeps the creature, and publishes releases that the worker serves under /live.",
          },
          [DIAGRAM],
        ),
        el("figcaption", { class: "note" }, [
          "The relay does no training. Our infrastructure serves static files and a tiny queue on free tiers.",
        ]),
      ]),
      el("h3", {}, ["Curriculum"]),
      el("ul", { id: "curriculum-list" }),
      el("p", { class: "note" }, [
        "Source: data/manifest.json. Public-domain texts, downloaded once from Project Gutenberg mirrors and committed.",
      ]),
      el("h3", {}, ["Exams that cannot be gamed"]),
      el("p", {}, [
        "Each book is cut into 2,000-character blocks. A secret key holds out 15% of them; training, sleep and browsers never see those blocks. They alternate between exam A, which makes decisions, and exam B, which confirms them and is what we report. A browser update must gain on A, not lose on B, not hurt any earlier lesson, and gain consistently across both exams.",
      ]),
    ]),
    el("section", { id: "safety", "aria-labelledby": "safety-h" }, [
      el("h2", { id: "safety-h" }, ["Safety and limits"]),
      el("ul", { class: "rules" }, [
        li(
          "Pause on surprise: if exam B suddenly improves by more than 0.5 bits per character in one step, or the creature writes a URL, it pauses (the first generation, first merge and first night on a new book are expected to jump and are exempt). Only a person can resume it. Feeding stays open while it is paused: updates wait in the queue until it resumes.",
        ),
        li(
          "No self-modification of the pipeline: it evolves weights, never its workflows, the relay, the exams or these rules.",
        ),
        li(
          "No outside actions: its world is its lessons. No network, no accounts, no running code anywhere.",
        ),
        li(
          "One-switch stop: disabling the two cycle workflows stops all growth. The last release stays public.",
        ),
        li("Honest reporting: stillborn generations, rejected merges and failed gates are all shown."),
      ]),
      el("h3", {}, ["Privacy"]),
      el("p", {}, [
        "Nothing runs on your device until you click Feed. A feed sends one quantised arm update (the generation, the hemisphere, the arm index, the numbers, and the random seed and step count that let us re-run it to check it), plus an anonymous random key kept in your browser so that updates can be weighted by their track record. Nothing else about you is sent. The relay keeps a salted hash of your address for one hour, for rate limiting, and deletes queued updates after three days at most.",
      ]),
      el("h3", {}, ["Honest limits"]),
      el("p", {}, [
        "This is a tiny model, about a hundred thousand parameters per hemisphere, trained on a few books. It produces letter patterns, not understanding. The general-intelligence gates are open research questions; most may fail, and failures are published.",
      ]),
    ]),
    el("section", { id: "prior-art", "aria-labelledby": "prior-h" }, [
      el("h2", { id: "prior-h" }, ["Prior art"]),
      el("ul", {}, [
        li(
          "Training in volunteers' browsers: MLitB (Meeds, Welling et al., NeurIPS 2014 demo); JSDoop (Morell, Camero and Alba, IEEE Access 2019); DistML.js (2024).",
        ),
        li(
          "Decentralised training at scale: Pluralis Research, Prime Intellect (INTELLECT-1) and Nous Research; Epoch AI notes their largest runs used about 1,000x less compute than frontier models.",
        ),
        li(
          "Fast and slow dual-memory continual learning: CLS-ER (Arani, Sarfraz and Zonooz, ICLR 2022) and DualNets (Pham, Liu and Hoi, 2021); sleep-inspired replay against forgetting (Bazhenov, Delanois and Krishnan).",
        ),
        li("Function-preserving growth: Net2Net (Chen, Goodfellow and Shlens, 2015)."),
      ]),
      el("p", {}, [
        "What we believe is new together, though we did not find prior work that combines them: hemispheres that swap between browser-fed daytime learning and CI-run night consolidation; growth by splitting the busiest arm, driven by evolution in public CI; a $0 design where CI is the evolution engine and the release history is the lineage; and a poisoning defence with no trusted training server.",
      ]),
    ]),
    el("footer", { class: "foot" }, [
      el("p", {}, [
        "Code, weights and every exam score are public: ",
        el("a", { href: "https://github.com/sharkkyyy10/octophin" }, ["github.com/sharkkyyy10/octophin"]),
        ". MIT licence.",
      ]),
    ]),
  ];
}
