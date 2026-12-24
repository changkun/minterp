// The cover, as the books page shows it, drawn for the link-preview images (make og): a
// small network, each unit shaded by how strongly it fires, and one circuit traced
// through it, with one unit under a lens. The title is laid over it by the engine.

import { rng } from "bookkit/figures/lib/random.ts";

const INK = "#0d0d0d", PAPER = "#f4f4f4", HOT = "#c2410c";
const f = (n: number) => n.toFixed(1);

export function coverArt(): string {
  const r = rng(7);
  const cols = 7, rows = 6;
  const X = (i: number) => 52 + i * 49, Y = (j: number) => 300 + j * 46;
  const circuit = [3, 1, 2, 4, 2, 1, 2];
  const lines: string[] = [], units: string[] = [];
  for (let i = 0; i < cols - 1; i++)
    for (let a = 0; a < rows; a++)
      for (let b = 0; b < rows; b++) lines.push(`<line x1="${X(i)}" y1="${Y(a)}" x2="${X(i + 1)}" y2="${Y(b)}"/>`);
  for (let i = 0; i < cols; i++)
    for (let j = 0; j < rows; j++)
      if (circuit[i] !== j) units.push(`<circle cx="${X(i)}" cy="${Y(j)}" r="6.5" fill="${INK}" fill-opacity="${(0.12 + 0.6 * r() ** 1.6).toFixed(2)}"/>`);
  const x = X(3), y = Y(circuit[3]), lens = 27, h = lens / Math.SQRT2;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 600" preserveAspectRatio="xMidYMid slice">
<rect width="400" height="600" fill="${PAPER}"/>
<g stroke="${INK}" stroke-opacity="0.08" stroke-width="0.8">${lines.join("")}</g>
<polyline points="${circuit.map((j, i) => `${X(i)},${Y(j)}`).join(" ")}" fill="none" stroke="${HOT}" stroke-width="2.2" stroke-linejoin="round"/>
<g>${units.join("")}</g>
<g fill="${HOT}">${circuit.map((j, i) => `<circle cx="${X(i)}" cy="${Y(j)}" r="7.5"/>`).join("")}</g>
<circle cx="${x}" cy="${y}" r="${lens}" fill="${PAPER}" fill-opacity="0.55" stroke="${INK}" stroke-width="1.6"/>
<circle cx="${x}" cy="${y}" r="11" fill="${HOT}"/>
<line x1="${f(x + h)}" y1="${f(y + h)}" x2="${f(x + h + 26)}" y2="${f(y + h + 26)}" stroke="${INK}" stroke-width="4" stroke-linecap="round"/>
</svg>`;
}
