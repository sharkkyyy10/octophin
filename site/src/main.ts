import "@fontsource/fraunces/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "./style.css";
import { mount } from "./app";

const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
const applyMotion = () => {
  document.documentElement.dataset.motion = reduce.matches ? "off" : "on";
};
applyMotion();
reduce.addEventListener("change", applyMotion);

const root = document.getElementById("app");
if (root) void mount(root);
