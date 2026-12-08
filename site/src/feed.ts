import type * as B from "../../brain/brain.js";
import type { Status } from "./data";
import { el } from "./dom";

// Placeholder until the browser training worker lands.
export function mountFeed(_status: () => Status | null, _creature: () => B.Creature | null): HTMLElement {
  return el("p", {}, ["Opt-in feeding opens soon: lend your browser for 60 seconds and one arm learns."]);
}
