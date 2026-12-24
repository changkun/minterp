// The website of the notes, built by bookkit: the engine in a checkout beside
// this repository (../bookkit), whose README documents every key below.
//
//   make site      build _site/ from the last commit
//   make dev       build the working tree and serve it

import { defineBook } from "bookkit/config.ts";

export default defineBook({
  bookkit: "716ef7d1ad06ba473e1a6e6ace50d7f9c2fdae01",
  title: "Interpretability by Hand",
  subtitle: "On a Model You Can Train",
  author: "Changkun Ou",
  repo: "https://github.com/changkun/minterp",
  url: "https://changkun.de/minterp/",
  // The notes in reading order, as they are in docs/. The landing page is the README.
  content: "docs",
  pages: ["01-read.md", "02-probe.md", "03-patch.md", "04-circuit.md", "05-features.md", "06-feature-circuit.md", "07-steer.md", "08-limits.md", "09-stack.md", "changelog.md"],
  home: "README.md",
  // The Chinese edition: the same notes under /zh/, the addresses above unchanged.
  translations: {
    zh: {
      content: "docs/zh",
      home: "README.zh.md",
      title: "动手学可解释性",
      subtitle: "拆解一个自己训练的语言模型",
      author: "欧长坤",
      // The series as a Chinese page names it. A book that has no Chinese edition yet
      // keeps its English name and address.
      series: {
        name: "AI 安全",
        items: [
          { label: "1", title: "Scalable Oversight 入门", url: "https://changkun.de/scalable-oversight/" },
          { label: "2", title: "AI 对齐", url: "https://changkun.de/alignbook/zh/" },
          { label: "3", title: "动手学可解释性", current: true },
          { label: "+", title: "从零实现语言模型", url: "https://changkun.de/minllm/zh/" },
        ],
      },
    },
  },
  // The picture a shared link shows, og-en.png and og-zh.png in site/, drawn from the
  // cover by `make og`.
  cover: "site/cover.ts",
  assets: "site",
  ogCss: { en: ".title { text-wrap: balance }" },
  // Rules for the Chinese pages, added to the engine's stylesheet.
  css: ["site/zh.css"],
  // A link from a note to a file of this repository becomes a page showing the
  // file. A link to a directory, such as runs/patch/, leads to it on GitHub.
  sources: { branch: "main", directories: true },
  // The figures are placed into the page as markup, so the theme switch reaches
  // them, and each opens large with pan and zoom.
  images: { inline: true, zoom: true },
  header: { logo: "site/logo.svg" },
  // The accent is the blue of the figures.
  theme: { accent: "#0b6fb8", "accent-ink": "#09588f", "accent-soft": "#e8f2fa", dark: { accent: "#58b0f0", "accent-ink": "#8cc8f5", "accent-soft": "#16293a" } },
  footer: {
    license: false,
    stats: false,
    author: { name: "Changkun Ou", url: "https://changkun.de" },
    org: { name: "Latere AI", url: "https://latere.ai", mark: "site/latere-mark.svg" },
  },
  series: {
    name: "AI safety",
    items: [
      { label: "1", title: "Scalable Oversight", url: "https://changkun.de/scalable-oversight/en/" },
      { label: "2", title: "AI Alignment", url: "https://changkun.de/alignbook/" },
      { label: "3", title: "Interpretability by Hand", current: true },
      { label: "+", title: "A Language Model from Scratch", url: "https://changkun.de/minllm/" },
    ],
  },
});
