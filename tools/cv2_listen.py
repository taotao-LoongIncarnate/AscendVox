"""Create and score private, counterbalanced, offline paired TTS listening forms."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from base64 import b64encode
import hashlib
from html import escape
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.tts_quality import tokens
from models.cosyvoice2.requests import decode_request
from tools.cv2_levels import decode_wave, level, matched_wav, measure
from tools.cv2_fetch import Failure, _parent, _directory, _install

STUDY = "cv2-listening-v1"
BALLOT = "cv2-ballot-v1"
METRICS = {"natural": "自然度", "content": "内容与发音", "voice": "参考音色相似度",
           "prosody": "节奏与重音", "emotion": "情绪与表达", "pauses": "停顿恰当性", "joins": "衔接流畅度"}
ISSUES = {"omission": "漏读", "misread": "错读", "repetition": "重复", "pause": "停顿异常",
          "drift": "音色漂移", "join": "接缝", "noise": "杂音", "expression": "表达不符"}
EN_METRICS = {"natural": "Naturalness", "content": "Words and pronunciation", "voice": "Voice match",
              "prosody": "Rhythm and stress", "emotion": "Emotion and tone", "pauses": "Pauses", "joins": "Smooth joins"}
MISREAD_TYPES = {"misread_name": "Wrong person’s name", "misread_place": "Wrong place name",
                 "misread_amount": "Wrong amount or currency"}
EN_ISSUES = {"omission": "Missing words", **MISREAD_TYPES, "misread": "Other misread",
             "repetition": "Repetition", "pause": "Odd pause", "drift": "Voice change", "join": "Abrupt join",
             "noise": "Noise", "expression": "Wrong expression"}
LANGUAGES = ("zh", "en")
# Static HTML and runtime text are localized before the private trials are inserted.
PAGE = {
    "lang": ("zh-CN", "en"),
    "title": ("语音听评 · 双样本对照", "Listening test · Compare two samples"),
    "heading": ("语音听评", "Listening test"),
    "navigation": ("题目导航", "Item navigation"),
    "previous": ("上一题", "Previous"),
    "next": ("下一题", "Next"),
    "target": ("目标文本", "Text to listen for"),
    "reference": ("参考音色", "Reference voice"),
    "guide": ("听评说明 · 请完整播放各段，在安静环境下使用相同音量",
              "How to rate · Listen to each clip in full at the same volume"),
    "listen": ("本页在本地运行。请佩戴耳机，以舒适音量从头听完参考和两段样本，再独立打分。"
               "参考音频只用于比较音色，参考说的话可能与目标不同。每段可重复播放。",
               "This page works offline. Use headphones in a quiet place. If there is a reference, listen to it "
               "for the voice only. The words may differ. Play both samples, replay as needed and rate each one independently."),
    "rate": ("1 很差　2 较差　3 一般　4 良好　5 优秀。请结合目标文本检查发音、遗漏和重复，留意停顿、语气、节奏和音色变化。"
             "听到突变、断音或拼接痕迹时在衔接项扣分，并标记问题。",
             "Compare the speech with the text. Check names, places, amounts and currency. Allow valid local "
             "pronunciations. Mark each error on the sample where you heard it. Listen for missing or repeated "
             "words, unnatural pauses, changes in voice and abrupt joins."),
    "finish": ("两段没有明显优劣时可选相当。若不熟悉语种或音频有问题，请标为无法评价。系统不会自动保存，可导出草稿供本页恢复。"
               "完成后导出答卷，仅按授权流程交还答卷文件。",
               "Choose No preference if the two samples are equally good. Skip the item if you cannot judge the "
               "language or play the clips. Download a draft before closing this page. Restore it here to continue. "
               "When finished, return only the final ballot through the agreed channel."),
    "comparison": ("对比评分", "Compare samples"),
    "preference": ("总体偏好", "Overall preference"),
    "proceed": ("保存本题并继续", "Continue"),
    "privacy": ("仅本页保存进度，关闭前请导出", "No autosave. Download your work before closing."),
    "files": ("文件操作", "File actions"),
    "draft": ("导出草稿", "Download draft"),
    "restore": ("恢复草稿", "Restore draft"),
    "noscript": ("请在允许本地脚本运行的浏览器中打开本页。", "Open this file in a browser that allows local scripts."),
}
LABELS = {
    "find": ("下一未填题", "Next unanswered"),
    "ballot": ("导出答卷", "Download ballot"),
    "skip": ("本题无法评价", "Cannot rate this item"),
    "resume": ("恢复本题评价", "Undo skip"),
    "choices": ({"A": "更喜欢 A", "B": "更喜欢 B", "tie": "两者相当"},
                {"A": "Prefer A", "B": "Prefer B", "tie": "No preference"}),
    "grades": (["很差", "较差", "一般", "良好", "优秀"], ["Very poor", "Poor", "Fair", "Good", "Excellent"]),
    "counts": ("已评分 {rated} · 已跳过 {skipped} · 待填 {left}", "Rated {rated} · Skipped {skipped} · Left {left}"),
    "position": ("第 {item} 题 / 共 {total} 题", "Item {item} of {total}"),
    "heard": ("已听完", "Played in full"),
    "pending": ("待听完", "To play"),
    "play": ("请完整播放音频后打分，可随时重听。", "Play each clip in full before rating. You can replay any clip."),
    "missing": ("请完成各项评分与总体偏好。", "Rate every category and select your overall preference."),
    "done": ("本题已完成。", "Item complete."),
    "skipped": ("本题已跳过，不计入评分。", "Skipped. This item will be excluded from the scores."),
    "partial": ("部分音频尚未播放，请从头完整听一遍。", "You missed part of this clip. Please replay it from the start."),
    "error": ("无法播放音频，请核对材料或标记本题无法评价。", "Playback failed. Check the file or skip this item."),
    "sample": ("样本", "Sample"),
    "rating": ("评分", "Rate sample"),
    "tags": ("听到的问题 · 可多选", "Issues you heard · Select all that apply"),
    "draft_saved": ("请在下载目录确认草稿文件已保存。", "Check your downloads for the draft file."),
    "ballot_saved": ("请在下载目录确认答卷文件已保存。", "Check your downloads for the final ballot file."),
    "replace": ("恢复草稿将替换当前进度，继续吗？", "Replace your current answers with this draft?"),
    "restored": ("草稿已恢复。", "Draft restored."),
    "invalid": ("草稿不匹配或数据无效，当前进度已保留。", "Invalid draft or wrong form. Your answers are unchanged."),
    "private": ("私有听评", "Private form"),
}
STRATA = ("language", "voice", "dialect", "length", "mode")
SIDES = ("baseline", "candidate")
MIB = 1024 * 1024
MAX_ITEMS, MAX_RATERS = 128, 32


def require(ok, message):
    if not ok:
        raise ValueError(message)


def code():
    return secrets.token_hex(16)


def pack(obj):
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def external(path):
    p = Path(path).absolute()
    require(p.anchor == "/" and p.name and ".." not in p.parts and not p.is_relative_to(ROOT)
            and ":" not in str(p) and "\\" not in str(p),
            "use a local path outside the source tree without '..'")
    return p


def read(path, limit):
    """Open each directory and the file without following links, even for absolute paths."""
    path = external(path)
    with _parent(path) as parent:
        old = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        require(stat.S_ISREG(old.st_mode) and old.st_nlink == 1 and 0 < old.st_size <= limit,
                "expected a nonempty regular file within size limits")
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as source:
            require(os.path.samestat(os.fstat(fd), old), "file changed while opening")
            data = source.read(limit + 1)
            now = os.fstat(fd)
            require(len(data) == now.st_size == old.st_size and now.st_ctime_ns == old.st_ctime_ns,
                    "file changed while reading")
            return data


def write(directory, name, data):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(name, flags, 0o600, dir_fd=directory)
    with os.fdopen(fd, "wb") as output:
        output.write(data)


@contextmanager
def publish(path):
    """A private staging area. RENAME_NOREPLACE publishes either a file or a directory."""
    target = external(path)
    name = ".listen-" + code()
    with _parent(target) as parent:
        try:
            os.stat(target.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ValueError("output already exists")
        os.mkdir(name, 0o700, dir_fd=parent)
        with _directory(name, parent, private=True) as stage:
            try:
                yield stage
                _install(stage, "result", parent, target.name)
            finally:
                if os.path.samestat(os.fstat(stage), os.stat(name, dir_fd=parent, follow_symlinks=False)):
                    shutil.rmtree(name, dir_fd=parent)


def audio(root, name, *, prompt=False):
    require(isinstance(name, str) and name and not name.startswith("//"), "invalid WAV path")
    path = external(root / name)
    require(path.is_relative_to(root) and path.suffix.lower() == ".wav", "WAV outside manifest directory")
    return measure(read(path, 32 * MIB), prompt)


def render(samples, meta, target):
    wav = matched_wav(samples, meta, target)
    meta.update(gain_db=target - meta["level"], output_sha256=digest(wav))
    return "data:audio/wav;base64," + b64encode(wav).decode("ascii")


def string(value, limit):
    require(isinstance(value, str) and value.strip() and len(value) <= limit
            and "\0" not in value and value.encode("utf-8"), "invalid text")
    return value


def pair(root, row):
    opts = row.get("listen", {})
    require(isinstance(opts, dict) and not opts.keys() - {"voice", "dialect", "length", "mode", "instruction"},
            "invalid listening options")
    name = string(row["id"], 128)
    reference = string(row["reference"], 4096)
    normalized = tokens(reference, "char")
    require(normalized, "empty text")
    strata = {"language": row["language"],
              "length": "short" if len(normalized) <= 20 else "medium" if len(normalized) <= 80 else "long"}
    strata.update({k: v for k, v in opts.items() if k != "instruction"})
    for item in strata.values():
        require(isinstance(item, str) and re.fullmatch(r"[\w.-]{1,48}", item), "unsafe grouping code")
    instruction = string(opts["instruction"], 1024) if "instruction" in opts else ""
    clips = {k: audio(root, row[k]["wav"]) for k in SIDES}
    if "prompt_wav" in row:
        clips["prompt"] = audio(root, row["prompt_wav"], prompt=True)
    target = min(-23., *(c for _, c, _ in clips.values()))
    require(target >= -45, "recordings too quiet to match safely")
    waveforms = {k: render(samples, meta, target) for k, (samples, _, meta) in clips.items()}
    private = dict(id=name, strata=strata, target_db=target, assets={k: meta for k, (_, _, meta) in clips.items()})
    blind = dict(reference=reference, instruction=instruction, language=strata["language"],
                 prompt=waveforms.get("prompt"), **{k: waveforms[k] for k in SIDES})
    return private, blind, normalized


def inputs(manifest, raters):
    raw = read(manifest, 16 * MIB)
    lines = raw.splitlines()
    require(1 <= len(lines) <= MAX_ITEMS, "expected 1..128 pairs")
    items, stimuli, seen, pairs, clusters = [], [], set(), set(), {}
    size = 0
    for i, line in enumerate(lines, 1):
        try:
            require(len(line) <= MIB, "manifest line too large")
            row = decode_request(line)
            private, blind, text = pair(manifest.parent, row)
            key = tuple(sorted(private["assets"][k]["output_sha256"] for k in SIDES))
            require(private["id"] not in seen and key not in pairs, "duplicate ID or audio pair")
            seen.add(private["id"])
            pairs.add(key)
        except (OSError, ValueError, AttributeError, TypeError, KeyError, OverflowError) as exc:
            raise ValueError(f"invalid listening pair on line {i}") from exc
        private["cluster"] = clusters.setdefault(text, len(clusters))
        items.append(private)
        stimuli.append(blind)
        size += sum(len(blind[k] or "") for k in (*SIDES, "prompt"))
        require(size <= 64 * MIB and size * raters <= 1024 * MIB, "split this panel into smaller studies")
    return digest(raw), items, stimuli


def design(items, raters):
    """Balance each item across raters and each language (and total) within rater."""
    rng = secrets.SystemRandom()
    groups = defaultdict(list)
    for idx, row in enumerate(items):
        groups[row["strata"]["language"]].append(idx)
    forms = []
    while len(forms) < raters:
        left = set()
        parity = rng.randrange(2)
        languages = list(groups)
        rng.shuffle(languages)
        for lang in languages:
            order = groups[lang][:]
            rng.shuffle(order)
            left.update(order[parity::2])
            parity ^= len(order) % 2
        for flip in (False, True):
            order = list(range(len(items)))
            rng.shuffle(order)
            trials = [dict(ticket=code(), item=i, candidate="A" if ((i in left) ^ flip) else "B") for i in order]
            forms.append(dict(id=code(), trials=trials))
            if len(forms) == raters:
                break
    rng.shuffle(forms)
    return forms


def template(ui_language="zh", *, review=False):
    slot = LANGUAGES.index(ui_language)
    path = Path(__file__).with_name("cv2_listen_review.html") if review else Path(__file__).with_suffix(".html")
    html = path.read_text(encoding="utf-8")
    labels = {**PAGE, **LABELS}
    html = re.sub(r"@([a-z_]+)@", lambda m: escape(labels[m[1]][slot]), html)
    for tag in ("script", "style"):
        body = html.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
        pin = b64encode(hashlib.sha256(body.encode()).digest()).decode()
        html = html.replace("@" + tag.upper() + "@", "sha256-" + pin)
    require(html.count("@DECK@") == 1, "invalid listening template")
    return html


def form_file(html, study, form, stimuli, *, ui_language="zh"):
    trials = []
    for t in form["trials"]:
        clip = stimuli[t["item"]]
        trial = {k: v for k, v in clip.items() if k not in SIDES}
        side = t["candidate"]
        trial.update(ticket=t["ticket"])
        trial[side] = clip["candidate"]
        trial["B" if side == "A" else "A"] = clip["baseline"]
        # Canonical A then B field order is essential to preserve blinding.
        trials.append({k: trial[k] for k in sorted(trial)})
    slot = LANGUAGES.index(ui_language)
    view = dict(study=study, form=form["id"], trials=trials, version=BALLOT,
                labels={name: values[slot] for name, values in LABELS.items()},
                metrics=EN_METRICS if ui_language == "en" else METRICS,
                issues=EN_ISSUES if ui_language == "en" else ISSUES)
    data = pack(view).replace(b"<", b"\\u003c").replace(b">", b"\\u003e").replace(b"&", b"\\u0026")
    return html.encode().replace(b"@DECK@", data)


def coordinator_page(info, stimuli, ui_language):
    """Private form assignments and scripts only. Audio stays in the listener pages."""
    items = [dict(text=clip["reference"], prompt="prompt" in item["assets"], strata=item["strata"])
             for item, clip in zip(info["items"], stimuli, strict=True)]
    view = dict(study=info["study"], version=BALLOT, forms=info["forms"], items=items,
                metrics=EN_METRICS if ui_language == "en" else METRICS,
                issues=EN_ISSUES if ui_language == "en" else ISSUES)
    data = pack(view).replace(b"<", b"\\u003c").replace(b">", b"\\u003e").replace(b"&", b"\\u0026")
    return template(ui_language, review=True).encode().replace(b"@DECK@", data)


def prepare(manifest, output, raters, *, ui_language="zh", review_page=False):
    require(type(raters) is int and 1 <= raters <= MAX_RATERS, "expected 1..32 listeners")
    require(ui_language in LANGUAGES, "unsupported form language")
    with publish(output) as stage:
        source, items, stimuli = inputs(external(manifest), raters)
        forms = design(items, raters)
        study = code()
        html = template(ui_language)
        os.mkdir("result", 0o700, dir_fd=stage)
        with _directory("result", stage, private=True) as folder:
            for name in ("forms", "keeper"):
                os.mkdir(name, 0o700, dir_fd=folder)
            with _directory("forms", folder, private=True) as panel:
                for form in forms:
                    data = form_file(html, study, form, stimuli, ui_language=ui_language)
                    form["sha256"] = digest(data)
                    write(panel, form["id"] + ".html", data)
            info = dict(format=STUDY, study=study, manifest_sha256=source, items=items, forms=forms)
            if ui_language != "zh":
                info["ui_language"] = ui_language
            key = pack(info)
            with _directory("keeper", folder, private=True) as keeper:
                write(keeper, "key.json", key)
                if review_page:
                    write(keeper, "Review.html", coordinator_page(info, stimuli, ui_language))
    return dict(items=len(items), raters=raters, key_sha256=digest(key), quality_approved=False)


def validate_key(data, expected):
    require(digest(data) == expected, "unblinding key digest mismatch")
    key = decode_request(data)
    require(key.get("ui_language", "zh") in LANGUAGES, "invalid form language")
    require(key["format"] == STUDY and re.fullmatch("[a-f0-9]{32}", key["study"]), "invalid key")
    forms, items = key["forms"], key["items"]
    require(isinstance(forms, list) and 1 <= len(forms) <= MAX_RATERS
            and isinstance(items, list) and 1 <= len(items) <= MAX_ITEMS, "invalid study size")
    seen = set()
    votes = [0] * len(items)
    for item in items:
        require("language" in item["strata"] and item["strata"].keys() <= set(STRATA)
                and type(item["cluster"]) is int and 0 <= item["cluster"] < len(items)
                and set(SIDES) <= item["assets"].keys() <= {*SIDES, "prompt"}, "invalid key item")
    for f in forms:
        trials = f["trials"]
        require(isinstance(trials, list) and len(trials) == len(items)
                and all(type(t["item"]) is int and t["candidate"] in ("A", "B") for t in trials)
                and {t["item"] for t in trials} == set(range(len(items))), "invalid key layout")
        for value in [f["id"], *(t["ticket"] for t in trials)]:
            require(re.fullmatch("[a-f0-9]{32}", value) and value not in seen, "invalid form code")
            seen.add(value)
        order = Counter()
        for trial in trials:
            idx = trial["item"]
            delta = 1 if trial["candidate"] == "A" else -1
            votes[idx] += delta
            order[items[idx]["strata"]["language"]] += delta
        require(max(map(abs, order.values())) <= 1 and abs(sum(order.values())) <= 1, "unbalanced order")
    require(max(map(abs, votes)) <= 1, "unbalanced item positions")
    return key


def validate_row(row, item, *, ui_language="zh"):
    if row.keys() == {"ticket", "skip"} and row["skip"] is True:
        return
    require(row.keys() == {"ticket", "preference", "A", "B"} and row["preference"] in ("A", "B", "tie"),
            "incomplete rating")
    metrics = set(METRICS)
    if "prompt" not in item["assets"]:
        metrics.remove("voice")
    for side in ("A", "B"):
        response = row[side]
        require(response.keys() == {"ratings", "issues"} and response["ratings"].keys() == metrics,
                "incomplete dimensions")
        require(all(type(x) is int and 1 <= x <= 5 for x in response["ratings"].values()), "invalid score")
        issues = response["issues"]
        allowed = EN_ISSUES if ui_language == "en" else ISSUES
        require(isinstance(issues, list) and len(issues) == len(set(issues)) and set(issues) <= allowed.keys(),
                "invalid issues")


def unblind(key, paths):
    items = key["items"]
    ui_language = key.get("ui_language", "zh")
    forms = {form["id"]: form for form in key["forms"]}
    require(1 <= len(paths) <= len(forms), "invalid number of responses")
    ballots = {}
    for path in paths:
        obj = decode_request(read(path, MIB))
        require(obj.keys() == {"format", "study", "form", "rows"} and obj["format"] == BALLOT
                and obj["study"] == key["study"], "incompatible ballot")
        fid = obj["form"]
        require(fid in forms and fid not in ballots, "unknown or duplicate form")
        rows = obj["rows"]
        require(isinstance(rows, list) and len(rows) == len(items), "return each item or explicitly skip")
        assigned = {t["ticket"]: t for t in forms[fid]["trials"]}
        ballots[fid] = {}
        for row in rows:
            ticket = row["ticket"]
            require(ticket in assigned and ticket not in ballots[fid], "unknown or duplicate item")
            validate_row(row, items[assigned[ticket]["item"]], ui_language=ui_language)
            ballots[fid][ticket] = row
    for f in forms.values():
        for trial in f["trials"]:
            idx = trial["item"]
            row = ballots.get(f["id"], {}).get(trial["ticket"])
            a = trial["candidate"]
            cell = dict(item=idx, rater=f["id"], cluster=items[idx]["cluster"],
                        strata=items[idx]["strata"], first=a == "A",
                        voice="prompt" in items[idx]["assets"])
            if ui_language == "en":
                cell["ui_language"] = ui_language
            if row is None:
                cell.update(status="missing")
            elif row.get("skip"):
                cell.update(status="skipped")
            else:
                b = "A" if a == "B" else "B"
                vote = {a: "candidate", b: "baseline", "tie": "tie"}[row["preference"]]
                cell.update(status="rated", vote=vote, candidate=row[a], baseline=row[b], chose=row["preference"])
            yield cell


def interval(value, n, low, high):
    # Fixed panel. One bounded contribution per independent reference text.
    if n < 2:
        return None
    radius = (high - low) * math.sqrt(math.log(40) / (2 * n))
    return [max(low, value - radius), min(high, value + radius)]


def paired(rows, metric=None):
    # Aggregate raters within item, then items within normalized text, then texts.
    by_item = defaultdict(list)
    for row in rows:
        if metric is None:
            values = ({"candidate": 1., "baseline": 0., "tie": .5}[row["vote"]],)
        elif metric in row["candidate"]["ratings"]:
            values = tuple(row[k]["ratings"][metric] for k in SIDES)
        else:
            continue
        by_item[row["cluster"], row["item"]].append(values)
    by_text = defaultdict(list)
    for (cluster, _), values in by_item.items():
        by_text[cluster].append(tuple(map(fmean, zip(*values))))
    n = len(by_text)
    count = sum(map(len, by_item.values()))
    result = dict(pairs=count, items=len(by_item), texts=n, ci95=None)
    if metric is not None:
        gaps = [0, 0]
        comparisons = 0
        for values in by_item.values():
            for x, y in combinations(values, 2):
                comparisons += 1
                gaps[0] += abs(x[0] - y[0])
                gaps[1] += abs(x[1] - y[1])
        result.update(rater_pairs=comparisons,
                      mean_abs_gap={k: gap / comparisons if comparisons else None for k, gap in zip(SIDES, gaps)})
    if n:
        means = [tuple(map(fmean, zip(*v))) for v in by_text.values()]
        avg = tuple(map(fmean, zip(*means)))
        if metric is None:
            result.update(candidate_share=avg[0], ci95=interval(avg[0], n, 0, 1))
        else:
            delta = avg[1] - avg[0]
            result.update(baseline=avg[0], candidate=avg[1], delta=delta, ci95=interval(delta, n, -4, 4))
    return result


def summarize(rows):
    rated = [r for r in rows if r["status"] == "rated"]
    votes, choices = Counter(r["vote"] for r in rated), Counter(r["chose"] for r in rated)
    counts = Counter(r["status"] for r in rows)
    buckets = defaultdict(Counter)
    issues = {side: Counter() for side in SIDES}
    issue_keys = EN_ISSUES if any(r.get("ui_language") == "en" for r in rows) else ISSUES
    for row in rated:
        buckets[row["item"]][row["vote"]] += 1
        for side in SIDES:
            flags = set(row[side]["issues"])
            # A name, place and amount error in one clip contribute one
            # misread to the existing per-item rate, plus the specific tags.
            if flags.intersection(MISREAD_TYPES):
                flags.add("misread")
            issues[side].update(flags)
    pairs = sum(math.comb(sum(v.values()), 2) for v in buckets.values())
    unequal = pairs - sum(math.comb(n, 2) for v in buckets.values() for n in v.values())
    return dict(assigned=len(rows), rated=len(rated), skipped=counts["skipped"], missing=counts["missing"],
                eligible_voice=sum(r["voice"] for r in rows),
                candidate_first_assigned=sum(r["first"] for r in rows),
                candidate_first_rated=sum(r["first"] for r in rated),
                position_votes={k: choices[k] for k in ("A", "B", "tie")},
                votes={k: votes[k] for k in (*SIDES, "tie")}, preference=paired(rated),
                metrics={name: paired(rated, name) for name in METRICS},
                issues={s: {k: issues[s][k] for k in issue_keys} for s in SIDES},
                disagreement=dict(rater_pairs=pairs, unequal=unequal, fraction=unequal / pairs if pairs else None))


def report(key_path, expected, paths):
    key = validate_key(read(key_path, 8 * MIB), expected)
    cells = list(unblind(key, paths))
    groups = defaultdict(lambda: defaultdict(list))
    for row in cells:
        groups["rater"][row["rater"]].append(row)
        # Numeric item positions correspond to manifest lines only in the keeper report.
        groups["line"][str(row["item"] + 1)].append(row)
        for field in STRATA:
            groups[field][row["strata"].get(field)].append(row)
    totals = summarize(cells)
    return dict(format="cv2-listening-report-v1", key_sha256=expected, manifest_sha256=key["manifest_sha256"],
                raters=len(key["forms"]), returned=len(paths), items=len(key["items"]),
                complete=totals["rated"] == len(cells), quality_approved=False, overall=totals,
                groups={k: [dict(group=label, **summarize(subset)) for label, subset in d.items()]
                        for k, d in groups.items()},
                uncertainty="pointwise 95% Hoeffding bounds over independent normalized texts, panel fixed")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid arguments. Use --help for usage.\n")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    mode = parser.add_subparsers(dest="mode", required=True)
    make = mode.add_parser("prepare", allow_abbrev=False, help="create private offline listening files")
    make.add_argument("manifest", type=Path, help="local paired JSONL")
    make.add_argument("--raters", type=int, required=True, help="one independent form per rater, 1..32")
    make.add_argument("--ui-language", choices=LANGUAGES, default="zh", help="listener interface language (default zh)")
    make.add_argument("--review-page", action="store_true", help="add a private, offline coordinator page")
    make.add_argument("--output", type=Path, required=True, help="new external study directory")
    check = mode.add_parser("report", allow_abbrev=False, help="unblind complete ballot files")
    check.add_argument("--key", type=Path, required=True, help="private keeper/key.json")
    check.add_argument("--expect", required=True, help="independently saved digest of the key file")
    check.add_argument("--output", type=Path, required=True, help="new private report file")
    check.add_argument("ballots", type=Path, nargs="+")
    opts = parser.parse_args(argv)
    try:
        if opts.mode == "prepare":
            print(json.dumps(prepare(opts.manifest, opts.output, opts.raters, ui_language=opts.ui_language,
                                     review_page=opts.review_page)))
            return 0
        with publish(opts.output) as stage:
            result = report(opts.key, opts.expect, opts.ballots)
            write(stage, "result", pack(result))
        print(json.dumps({k: result["overall"][k] for k in ("assigned", "rated", "skipped", "missing")}))
        return int(not result["complete"])
    except (OSError, Failure, KeyError, TypeError, ValueError, AttributeError, OverflowError, RecursionError) as exc:
        # No raw arguments, paths, answers, IDs or file contents in diagnostics.
        if type(exc) is ValueError and re.fullmatch(r"invalid listening pair on line \d+", str(exc)):
            print(str(exc), file=sys.stderr)
        else:
            print("Invalid or unavailable study materials. Check local paths, schema, digest and permissions.",
                  file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
