import { el } from "./dom";

export async function mount(root: HTMLElement): Promise<void> {
  const main = el("main", { id: "main" });
  main.append(
    el("section", { class: "hero", id: "hero" }, [
      el("h1", {}, ["Octophin"]),
      el("p", { class: "mission" }, [
        "The first open, crowd-grown creature that keeps learning without forgetting, as a measurable step toward general intelligence.",
      ]),
    ]),
  );
  root.append(main);
}
