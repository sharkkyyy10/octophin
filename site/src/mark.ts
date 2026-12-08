// The octopus-dolphin mark: a dolphin's arched back with octopus arms below. The arms
// sway only while <html data-motion="on">; CSS stops them under prefers-reduced-motion.
const NS = "http://www.w3.org/2000/svg";

function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string>,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

export function mark(): SVGSVGElement {
  const root = svg("svg", {
    viewBox: "0 0 200 200",
    class: "mark",
    role: "img",
    "aria-labelledby": "mark-title",
  });
  const title = svg("title", { id: "mark-title" });
  title.textContent = "Octophin: a dolphin's back with octopus arms";
  root.append(title);
  const glow = svg("circle", { cx: "100", cy: "92", r: "70", fill: "url(#mark-g)", opacity: "0.35" });
  const defs = svg("defs", {});
  const grad = svg("radialGradient", { id: "mark-g" });
  grad.append(
    svg("stop", { offset: "0", "stop-color": "#5EF2D6" }),
    svg("stop", { offset: "1", "stop-color": "#050B14" }),
  );
  defs.append(grad);
  root.append(defs, glow);
  root.append(
    svg("path", {
      d: "M40 98 C46 56 82 34 118 40 C140 44 156 58 162 76 L176 70 L168 88 C160 104 140 112 118 112 L70 112 C56 112 44 108 40 98 Z",
      fill: "#0B1626",
      stroke: "#5EF2D6",
      "stroke-width": "3",
      "stroke-linejoin": "round",
    }),
    svg("path", {
      d: "M98 42 L108 22 L120 42",
      fill: "#0B1626",
      stroke: "#5EF2D6",
      "stroke-width": "3",
      "stroke-linejoin": "round",
    }),
    svg("circle", { cx: "138", cy: "74", r: "4", fill: "#FF8FD8" }),
  );
  const arms = svg("g", {
    class: "arms",
    fill: "none",
    stroke: "#5EF2D6",
    "stroke-width": "3",
    "stroke-linecap": "round",
  });
  const xs = [58, 72, 86, 100, 114, 128, 142, 156];
  xs.forEach((x, i) => {
    const bend = i % 2 === 0 ? 12 : -12;
    const p = svg("path", {
      d: `M${x} 110 C${x + bend} 130 ${x - bend} 150 ${x + bend / 2} 172`,
      class: "arm",
      style: `animation-delay:${(i * 0.18).toFixed(2)}s`,
    });
    arms.append(p);
  });
  root.append(arms);
  return root;
}
