"""Build a versioned, offline documentation tree from reviewed public files only."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import posixpath
import re
import sys
import tempfile
import tomllib
import unicodedata
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_media

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/site"
REPO = "https://github.com/taotao-LoongIncarnate/AscendVox"
GIT = REPO + "/releases/tag/v0.1.0.dev2"
DIRECTORIES = {"app/faster_whisper": "app/faster_whisper/__init__.py"}
MENU = [
    ("README.md", "Home", "首页"),
    ("docs/start.md", "First inference", "首次推理"),
    ("docs/demo.md", "Listen & stream", "试听与流式演示"),
    ("docs/components.md", "Package matrix", "组件兼容矩阵"),
    ("docs/sdk.md", "Python SDK", "Python SDK"),
    ("docs/installation.md", "Ascend & Docker", "昇腾与 Docker"),
    ("docs/compatibility.md", "Weights", "权重兼容性"),
    ("docs/maintenance.md", "Release & rollback", "发布与回滚"),
    ("docs/validation.md", "Validation", "验证方法"),
    ("docs/rebuild.md", "Native kits", "原生套件"),
    ("CONTRIBUTING.md", "Contribute", "参与开发"),
    ("CHANGELOG.md", "Changelog", "变更记录"),
]
EN_ZH = {p: p[:-3] + ".zh-CN.md" for p, _, _ in MENU if p in {
    "README.md", "docs/start.md", "docs/demo.md", "docs/components.md", "docs/installation.md"}}
EN_ZH["docs/python-builds.md"] = "docs/python-builds.zh-CN.md"
ZH_EN = {v: k for k, v in EN_ZH.items()}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def version():
    return tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["tool"]["ascendvox"]["project"]["version"]


def files():
    names = (ASSETS / "pages.txt").read_text("utf-8").splitlines()
    require(names == sorted(set(names)), "sort and deduplicate the public page list")
    for name in names:
        path = ROOT / name
        require(path.resolve(strict=True) == path and path.is_file() and path.is_relative_to(ROOT)
                and ".." not in path.parts and not name.startswith("/") and "\\" not in name
                and (path.suffix in (".md", ".py", ".html", ".mjs", ".js", ".sh", ".toml", ".txt", ".in",
                                     ".lock", ".csv", ".json", ".sha256", ".yml") or path.name in ("LICENSE", "Dockerfile")),
                "invalid public page " + name)
    return names


def page(name):
    if name.startswith(".github/"):
        name = name[1:]
    if name == "README.md":
        return "index.html"
    if name == "README.zh-CN.md":
        return "zh/index.html"
    if name.endswith(".md"):
        return name[:-3] + ".html"
    return "code/" + name + ".html"


def relative(origin, path):
    return quote(posixpath.relpath(path, posixpath.dirname(page(origin)) or "."), safe="/.-_")


def slug(title, used):
    # Match GitHub's common heading anchors, including CJK letters and duplicate titles.
    text = "".join(c for c in title.lower() if c in " -_" or unicodedata.category(c)[0] in "LMN")
    base = text.replace(" ", "-")
    require(base, "empty heading")
    label = base
    while label in used:
        used[base] += 1
        label = base + "-" + str(used[base])
    used[label] = 0
    return label


def plain(token):
    return "".join(c.content for c in token.children or () if c.type in ("text", "code_inline", "image"))


def parse(md, name):
    content = (ROOT / name).read_text("utf-8")
    if not name.endswith(".md"):
        return {"title": name, "sections": [], "source": content}
    tokens = md.parse(content)
    sections, used = [], Counter()
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            title = plain(tokens[i + 1])
            anchor = slug(title, used)
            token.attrSet("id", anchor)
            sections.append((token.tag, title, anchor))
    title = next((title for tag, title, _ in sections if tag == "h1"), name)
    return dict(title=title, sections=sections, tokens=tokens)


def resolve(origin, href, pages):
    u = urlsplit(href)
    if u.scheme:
        require(u.scheme in ("https", "http", "mailto") and not u.username and not u.password,
                f"unexpected link in {origin}: {href}")
        return href
    path = unquote(u.path)
    require(not u.netloc and not u.query and not path.startswith("/") and "\\" not in path,
            f"unsafe relative link in {origin}: {href}")
    name = posixpath.normpath(posixpath.join(posixpath.dirname(origin), path)) if path else origin
    if (ROOT / name).is_dir():
        name = DIRECTORIES.get(name, name + "/README.md")
    require(name in pages, f"missing target in {origin}: {href} ({name})")
    anchor = unquote(u.fragment)
    require(not anchor or any(label == anchor for _, _, label in pages[name]["sections"]),
            f"missing anchor in {origin}: {href}")
    return relative(origin, page(name)) + ("#" + quote(anchor) if anchor else "")


def render(md, name, pages):
    item = pages[name]
    if "source" in item:
        return '<h1>' + escape(name) + '</h1><pre class="source"><code>' + escape(item["source"]) + '</code></pre>'
    for token in item["tokens"]:
        for part in token.children or ():
            if part.type == "link_open":
                part.attrSet("href", resolve(name, part.attrGet("href"), pages))
            elif part.type == "image":
                # Offline pages never load a third-party pixel, badge or font.
                part.type = "text"
                part.attrs = {}
    return md.renderer.render(item["tokens"], md.options, {})


def player(origin, media, zh):
    record = demo_media.inventory()
    def t(en, cn):
        return cn if zh else en

    def audio(key, title):
        if not media:
            return ""
        src = relative(origin, "media/" + key)
        return (f'<figure><figcaption>{title}</figcaption><audio controls preload="metadata" '
                f'aria-label="{title}" src="{src}"></audio></figure>')
    trace = escape(json.dumps(record["events"], ensure_ascii=False, separators=(",", ":")))
    chunks = escape(json.dumps(record["chunks"]))
    note = t("Recorded CPU outputs · playback follows input samples, not inference time.",
             "CPU 实推回放，按输入采样进度显示字幕，不能用来测量时延。")
    if not media:
        note = t("Trace only. Build with --demo for the four reviewed WAV files.",
                 "当前为字幕轨迹版。用 --demo 构建后可以播放四段已核验音频。")
    return f'''<section id="listen" class="listening" data-events="{trace}" data-chunks="{chunks}">
      <h2>{t("Listen to the pipeline", "从语音输入到合成输出")}</h2><p>{note}</p>
      <div class="pairs"><section class="listen-input">
        {audio("input.wav", t("Input · Flite SLT", "输入 · Flite SLT"))}
        <button type="button" id="replay">{t("Replay partials", "回放增量识别")}</button>
        <output id="hypothesis" aria-live="polite">…</output>
        <progress max="40640" value="0" aria-label="{t("Samples", "采样进度")}"></progress>
        <p id="packet">0 / {len(record['events'])}</p>
      </section><section class="listen-output">
        {audio("reference.wav", t("Synthetic reference", "合成参考音"))}
        {audio("reply.wav", t("CosyVoice 2 · one response", "CosyVoice 2 · 整句"))}
        <div class="piece">{audio("chunks.wav", t("CosyVoice 2 · streamed PCM", "CosyVoice 2 · 分块 PCM"))}</div>
        <output id="chunk"></output></section></div></section>'''


def layout(name, pages, body, ver, media):
    zh = name in ZH_EN
    base = ZH_EN.get(name, name)
    lang = "zh-CN" if zh else "en"
    def t(en, cn):
        return cn if zh else en

    def target(item):
        return EN_ZH.get(item, item) if zh else item

    def url(item):
        require(item in pages, "missing navigation page: " + item)
        return relative(name, page(item))

    home = url(target("README.md"))
    other = url(ZH_EN.get(name, "README.md") if zh else EN_ZH.get(name, "README.zh-CN.md"))
    languages = t("中文", "English")
    links = []
    for path, en, cn in MENU:
        state = ' aria-current="page"' if base == path else ""
        links.append(f'<a{state} href="{url(target(path))}">{escape(t(en, cn))}</a>')
    sections = "".join(f'<a href="#{quote(k)}">{escape(title)}</a>' for tag, title, k in pages[name]["sections"]
                       if tag == "h2")
    title = escape(pages[name]["title"])
    assets = relative(name, "assets")
    if base == "docs/demo.md":
        body = body.replace("</h1>", "</h1>" + player(name, media, zh), 1)
    if base == "README.md":
        body = ('<div class="intro"><strong>AscendVox</strong><span>' +
                t("Speech inference on Ascend", "昇腾语音推理") + '</span><a href="' + url(target("docs/demo.md")) +
                '">' + t("Listen to a sample", "试听样例") + ' →</a></div>') + body
    index = relative(name, "contents.html")
    return f'''<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer"><meta http-equiv="Content-Security-Policy"
content="default-src 'none'; script-src 'self'; style-src 'self'; media-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'">
<title>{title} · AscendVox {ver}</title>
<link href="{assets}/site.css" rel="stylesheet"><script src="{assets}/search.js" defer></script>
<script src="{assets}/site.js" defer></script></head>
<body data-base="{relative(name, '.')}"><a class="skip" href="#main">{t("Skip to content", "跳至正文")}</a>
<header><nav aria-label="{t("Documentation", "文档")}"><a class="brand" href="{home}">AscendVox</a>
<details><summary>v{ver}</summary><div><a href="{home}">{ver} · {t("candidate", "候选")}</a>
<a href="{GIT}">0.1.0.dev2 · GitHub ↗</a></div></details>
<a href="{other}" hreflang="{t("zh-CN","en")}">{languages}</a><a href="{index}">{t("Index", "索引")}</a>
<div class="finder"><input id="search" type="search" autocomplete="off"
 placeholder="{t("Find a guide…", "查找文档…")}" aria-label="{t("Search", "搜索")}"><div id="results" hidden></div></div>
</nav></header><div class="layout">
<aside><nav aria-label="{t("Guides", "指南")}">{''.join(links)}</nav></aside>
<main id="main">{body}
<footer>AscendVox · {ver} · <a href="{url("NOTICE.md")}">{t("Notices", "许可说明")}</a> ·
<a href="{url("SECURITY.md")}">{t("Security", "安全")}</a></footer></main>
<nav class="toc" aria-label="{t("On this page", "本页目录")}">{sections}</nav>
</div></body></html>
'''


def build(output, media=None):
    output = output.absolute()
    require(not output.exists() and not output.is_symlink() and not output.resolve().is_relative_to(ROOT),
            "use a new output directory outside the checkout")
    md = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable(["table", "strikethrough"])
    pages = {name: parse(md, name) for name in files()}
    require(len(set(map(page, pages))) == len(pages) and "contents.html" not in map(page, pages),
            "ambiguous site destinations")
    searchable = [[p["title"], page(k), " ".join(t for level, t, _ in p["sections"] if level == "h2")]
                  for k, p in pages.items() if k.endswith(".md")]
    ver = version()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "site"
        assets = dest / "assets"
        assets.mkdir(parents=True)
        for static in ("site.css", "site.js"):
            path = ASSETS / static
            require(path.resolve(strict=True) == path, "linked site asset")
            (assets / static).write_bytes(path.read_bytes())
        index = json.dumps(searchable, ensure_ascii=True, separators=(",", ":"))
        (assets / "search.js").write_text("window.AscendVoxIndex=" + index + ";\n", "utf-8")
        if media:
            demo_media.verify(media.absolute())
            (dest / "media").mkdir()
            for key in demo_media.MEDIA:
                (dest / "media" / key).write_bytes((media / key).read_bytes())
            demo_media.verify(dest / "media")
        for name in pages:
            content = render(md, name, pages)
            target = dest / page(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(layout(name, pages, content, ver, media), "utf-8")
        links = "".join(f'<li><a href="{quote(path)}">{escape(title)}</a></li>' for title, path, _ in searchable)
        pages["contents.md"] = dict(title="Documentation · 文档索引", sections=[])
        html = layout("contents.md", pages, "<h1>Documentation · 文档索引</h1><ul>" + links + "</ul>", ver, media)
        (dest / "contents.html").write_text(html, "utf-8")
        dest.rename(output)
    return dict(version=ver, guides=len(searchable), pages=len(pages), audio=len(demo_media.MEDIA) if media else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demo", type=Path, help="reviewed WAVs exported with tools/demo_media.py")
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.demo), sort_keys=True))
