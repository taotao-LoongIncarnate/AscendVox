"use strict";
const zh = document.documentElement.lang === "zh-CN";
const choose = (en, cn) => zh ? cn : en;
const search = document.querySelector("#search");
const list = document.querySelector("#results");
const version = document.querySelector("header details");
search.addEventListener("input", () => {
  const query = search.value.trim().toLowerCase();
  list.replaceChildren();
  list.hidden = !query;
  if (!query) return;
  const hits = window.AscendVoxIndex.filter(row => row.join(" ").toLowerCase().includes(query));
  const score = ([title, path]) => {
    const stem = path.split("/").at(-1).toLowerCase().replace(/(\.zh-cn)?\.html$/, "");
    const local = path.includes(".zh-CN.") || path === "zh/index.html";
    const priority = stem === query ? 0 : (title.toLowerCase().includes(query) ? 2 : (stem.includes(query) ? 4 : 6));
    return priority + Number(zh !== local);
  };
  hits.sort((a, b) => score(a) - score(b));
  for (const [title, path] of hits.slice(0, 15)) {
    const link = document.createElement("a");
    link.href = document.body.dataset.base + "/" + path;
    link.textContent = title;
    list.append(link);
  }
  if (!hits.length) list.textContent = choose("No results", "未找到匹配文档");
});
search.addEventListener("keydown", e => {
  if ((e.key === "Enter" || e.key === "ArrowDown") && !list.hidden && list.firstElementChild) {
    e.preventDefault();
    if (e.key === "Enter") list.firstElementChild.click();
    else list.firstElementChild.focus();
  }
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { list.hidden = true; version.open = false; }
});
document.addEventListener("click", e => {
  if (!e.target.closest(".finder")) list.hidden = true;
  if (!version.contains(e.target)) version.open = false;
});
for (const block of document.querySelectorAll("pre:not(.source)>code")) {
  const button = document.createElement("button");
  button.type = "button";
  button.classList.add("copy");
  const label = choose("Copy", "复制");
  button.textContent = label;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(block.textContent);
      button.textContent = choose("Copied", "已复制");
    } catch {
      const r = document.createRange();
      r.selectNodeContents(block);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(r);
      button.textContent = choose("Press Ctrl/Cmd+C", "按 Ctrl/Cmd+C");
    }
    setTimeout(() => { button.textContent = label; }, 2200);
  });
  block.parentElement.append(button);
}
const panel = document.querySelector("#listen");
if (panel) {
  const rows = JSON.parse(panel.dataset.events);
  const end = rows.at(-1).samples;
  const text = panel.querySelector("#hypothesis");
  const packet = panel.querySelector("#packet");
  const progress = panel.querySelector("progress");
  progress.max = end;
  const player = panel.querySelector(".listen-input audio");
  const reply = panel.querySelector(".piece audio");
  let anim;
  const show = n => {
    const i = rows.findLastIndex(row => row.samples <= n);
    const row = rows[i];
    const words = row?.text || "…";
    if (text.textContent !== words) text.textContent = words;
    progress.value = n;
    const state = row?.final ? choose("Final", "最终") : choose("Partial", "增量");
    packet.textContent = state + " · " + (i + 1) + " / " + rows.length + " · " + (row?.samples || 0) + " PCM";
  };
  const animate = () => {
    cancelAnimationFrame(anim);
    show(Math.round(player.currentTime * 16000));
    if (!player.paused && !player.ended) anim = requestAnimationFrame(animate);
  };
  if (player) {
    for (const event of ["play", "seeked", "timeupdate", "pause"]) player.addEventListener(event, animate);
    player.addEventListener("ended", () => show(end));
  }
  for (const audio of panel.querySelectorAll("audio")) {
    audio.addEventListener("play", () => {
      for (const other of panel.querySelectorAll("audio")) if (other !== audio) other.pause();
    });
  }
  panel.querySelector("#replay").addEventListener("click", async () => {
    cancelAnimationFrame(anim);
    show(0);
    if (player) {
      player.currentTime = 0;
      try { await player.play(); animate(); return; } catch { /* Play the trace alone. */ }
    }
    const start = performance.now();
    const step = now => {
      const n = Math.min(end, Math.max(0, Math.floor(16 * (now - start))));
      show(n);
      if (n < end) anim = requestAnimationFrame(step);
    };
    anim = requestAnimationFrame(step);
  });
  if (reply) {
    const sizes = JSON.parse(panel.dataset.chunks);
    const update = () => {
      let n = Math.round(reply.currentTime * 24000);
      let i = 0;
      while (i < sizes.length - 1 && n >= sizes[i]) n -= sizes[i++];
      panel.querySelector("#chunk").textContent = choose("Chunk ", "分块 ") + (i + 1) + " / " + sizes.length
        + " · " + sizes[i] + choose(" samples", " 个采样点");
    };
    reply.addEventListener("timeupdate", update);
    update();
  }
}
