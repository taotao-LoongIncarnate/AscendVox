"""Generate private, versioned CosyVoice 2 trials and pair local SDK streams."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.tts_quality import tokens
from models.cosyvoice2 import SpeechTokenLimit
from models.cosyvoice2.requests import decode_request, validate_request
from models.cosyvoice2.voice_pack import _name
from tools import cv2_listen as listen
from tools.cv2_fetch import _directory

SCHEMA = "cv2-cases-v1"
CAPTURE = "cv2-cases-packets-v1"
PROFILES = ("quick", "full", "west-africa")
BATCHES = ("content", "readings", "style", "joins")
ASR = ("content", "joins")
RATE = 24000


@dataclass(frozen=True)
class Case:
    key: str
    batch: str
    language: str
    focus: str
    text: str
    note: str
    mode: str = "zero_shot"
    reference: str = ""
    instruction: str = ""
    dialect: str = ""
    variants: tuple = ()


def _west_africa():
    """Separate English lexical checks from monetary readings and unvalidated language probes."""
    for key, focus, text, note in (
        ("ng-bus", "transport name place", "Chidi, please let me know when the bus gets to Yaba.",
         "Check Chidi and Yaba, including the final vowel."),
        ("ng-callback", "customer_service question name place",
         "Good afternoon, Amina. Has your parcel arrived in Abuja?",
         "Listen for the pause after the greeting and the question about delivery."),
        ("ng-transfer", "payment confirmation negation",
         "Your transfer is still pending. Please do not send the money again.",
         "Check that the warning remains negative and the transfer is still pending."),
        ("ng-directions", "address place",
         "In Ibadan, look for the blue gate opposite the market, just past the bakery.",
         "Check the place name and the relative positions of the landmarks."),
        ("gh-trotro", "transport name place", "Ama, is this the trotro going to Madina?",
         "Check the local transport term, Ama and Madina. Review spacing in the transcript."),
        ("gh-callback", "customer_service question name place",
         "Good morning, Kwame. Would you like to collect your order in Kumasi?",
         "Check the greeting, both names and the question ending."),
        ("gh-mobile-money", "mobile_money confirmation",
         "Your mobile money payment has gone through. You can collect your receipt at the counter.",
         "Confirm that the status is successful and that the second sentence is complete."),
        ("gh-directions", "address place",
         "When you get to Cape Coast, turn left at the junction and stop by the pharmacy.",
         "Check Cape Coast, the direction and the last landmark."),
    ):
        yield Case(key, "content", "en", focus, text, note, mode="cross_lingual", dialect="en-"+key[:2].upper())

    yield Case("ng-fare", "readings", "en", "money naira kobo transport",
               "The return fare is ₦2,350.50, including the booking fee.",
               "Check naira and kobo separately. The fee is already included.",
               mode="cross_lingual", dialect="en-NG",
               variants=("two thousand three hundred and fifty naira and fifty kobo",
                         "two thousand three hundred fifty naira and fifty kobo"))
    yield Case("gh-mobile-refund", "readings", "en", "money cedi pesewa mobile_money",
               "We have refunded GH₵85.25 to your mobile money wallet.",
               "Check cedis, pesewas and the direction of the refund.",
               mode="cross_lingual", dialect="en-GH",
               variants=("eighty-five Ghana cedis and twenty-five pesewas", "eighty-five cedis and twenty-five pesewas"))

    # The generic evaluator has no ASR policy for these languages. Keep their
    # names explicit for the listening panel and never treat them as English.
    for key, language, text, meaning in (
        ("ng-pidgin", "Nigerian Pidgin", "Abeg, how much be the fare from here to Ikeja?", "asking the fare to Ikeja"),
        ("ng-yoruba", "Yoruba", "Ẹ jọ̀wọ́, ẹ fún mi ní omi díẹ̀.", "politely asking for a little water"),
        ("ng-igbo", "Igbo", "Biko, ego ole ka achịcha a na-eri?", "asking the price of this bread"),
        ("ng-hausa", "Hausa", "Don Allah, nawa ne kuɗin tafiya zuwa Kano?", "asking the fare to Kano"),
        ("gh-twi-akan", "Twi (Akan)", "Mepa wo kyɛw, eyi bo yɛ sɛn?", "asking how much this costs"),
        ("gh-ewe", "Ewe", "Akpe na wò le wò kpekpeɖeŋu ta.", "thanking someone for their help"),
    ):
        yield Case(key, "style", "mul", "language_probe native_review",
                   text, f"{language} native review required. Check wording and pronunciation for {meaning}.",
                   mode="cross_lingual", dialect=key)

    yield Case("ng-enugu", "joins", "en", "long route question seam drift",
               "Before we leave Enugu, please check that the name on your ticket matches the name on your luggage tag. "
               "Are you getting off in Nsukka? If you are, keep your smaller bag with you and let the driver know. "
               "When we pull in, wait until the bus has stopped, then take a moment to check the seat beside you. "
               "Someone left a red umbrella there on the last trip.",
               "Check both towns, the short question, the pause before the last reminder and the final word.",
               mode="cross_lingual", dialect="en-NG")
    yield Case("gh-accra", "joins", "en", "long service question seam drift",
               "Thanks for calling our shop in Accra. I have checked with the driver, and your parcel is on its way "
               "to Tema. Will someone be there to receive it? If the gate is closed when the driver arrives, "
               "we will call you first. We can also leave the parcel at the collection point near the station, "
               "but only if you agree. Which option would you prefer?",
               "Check the change of destination, question boundaries, the consent condition and the final question.",
               mode="cross_lingual", dialect="en-GH")


def cases(profile):
    """Keep the shared prefix in a fixed order. References never use the frontend under test."""
    if profile not in PROFILES:
        raise ValueError("unknown profile")
    if profile == "west-africa":
        yield from _west_africa()
        return
    for lang, text, note in (
        ("zh", "窗边的薄荷刚发芽，今天先别浇水。", "听清否定词和句尾。"),
        ("en", "Please move the blue basket away from the open window.", "Listen for the prepositions and final noun."),
        ("ja", "小さな庭で、白い花が静かに咲きました。", "助詞と文末まで聞き取れるか確認。"),
        ("ko", "비가 그치면 작은 다리를 건너서 만나요.", "조사와 마지막 어미가 선명한지 확인하세요."),
    ):
        yield Case(lang + "-plain", "content", lang, "lexical short", text, note,
                   mode="zero_shot" if lang == "zh" else "cross_lingual")
    yield Case("zh-temperature", "readings", "zh", "minus decimal unit",
               "气温降到−2.05℃，夜里又回升了3.5℃。", "核对负号、零和两处单位。",
               reference="气温降到负二点零五摄氏度，夜里又回升了三点五摄氏度。")
    yield Case("en-ticket", "readings", "en", "time money",
               "At 08:05 the last ticket cost $3.25.", "Check the time and both parts of the price.",
               reference="At eight oh five the last ticket cost three dollars and twenty-five cents.",
               variants=("eight oh five", "five past eight"))
    yield Case("zh-en", "readings", "mul", "code_switch initialism",
               "打开 USB 接口旁边的小盖子，按一下 Reset 再松手。", "听字母是否齐全，检查英汉切换前后的停顿。",
               mode="cross_lingual")
    yield Case("zh-serial", "readings", "zh", "leading_zero version",
               "请核对编号0007，再检查版本v2.8。", "编号逐位读，保留三个前导零，另核对版本标记。",
               variants=("V 二点八", "V two point eight"))
    yield Case("yue-pier", "style", "yue", "dialect particles",
               "我哋聽朝喺碼頭等，記得帶遮呀。", "由粤语听评员判断助词、声调与句尾语气。",
               mode="instruct2", instruction="请用自然的广东话提醒朋友。", dialect="cantonese")
    yield Case("zh-emphasis", "style", "zh", "tag stress",
               "请把<strong>最后一层</strong>留给小苗。", "听“最后一层”是否受到强调，标签不能被念出。",
               reference="请把最后一层留给小苗。")
    yield Case("zh-relief", "style", "zh", "instruction emotion",
               "原来小船就在桥下，我们终于找到它了。", "听语气变化，指令不能被念出。",
               mode="instruct2", instruction="先轻声确认，再用松了一口气的语气说完。")
    trail = (
        ("石阶尽头", "一只晒太阳的橘猫", "它听见脚步就躲进树丛"),
        ("木桥下面", "一片打着旋的落叶", "它绕过石头慢慢漂远"),
        ("茶棚旁边", "一把倒扣的蓝伞", "伞尖还挂着几粒亮晶晶的水珠"),
    )
    yield Case("zh-trail", "joins", "zh", "long pause seam drift",
               "雨停以后，我带着画本沿河散步。出门时，隔壁的阿姨问我，今天想画点什么？"
               "我还没有想好，就答应回来时让她先看一眼。" +
               "".join(f"走到{place}，我看见{thing}。{end}。" for place, thing, end in trail) +
               "回到家，我把这一路的小发现画在同一张纸上，趁天还亮着，就跑去敲隔壁的门。"
               "阿姨看了又看，指着角落里一串小小的脚印，笑着问我，那只猫后来去哪儿了？",
               "检查三个地点顺序、句间停顿和收尾音色。")
    stops = (("workshop", "brass bell", "It hangs from the wide beam just above the door."),
             ("market", "green awning", "A row of empty fruit baskets stands in its shade."),
             ("station", "wooden clock", "Look up at the brick tower on the far side of the square."))
    yield Case("en-route", "joins", "en", "long question seam repetition",
               "Look at the map before you leave the library. Follow the dotted path until you reach the canal. " +
               " ".join(f"Can you find the {item} near the {place}? {clue}" for place, item, clue in stops) +
               " Mark each answer on your map, then walk back along the canal and compare your notes with a friend. "
               "If you noticed anything else on the way, draw it in the space below the map.",
               "Check the three questions, their order, pauses and the final phrase.", mode="cross_lingual")
    if profile == "quick":
        return

    for lang, text in (
        ("zh", "有人敲门吗？我听见的好像只是风声。"),
        ("en", "Did you pack a coat? The ferry deck can get cold after sunset."),
        ("ja", "もう出発しますか。切符は青いかばんに入れました。"),
        ("ko", "문을 닫았나요? 복도에 아직 불이 켜져 있어요."),
    ):
        yield Case(lang + "-question", "content", lang, "question lexical",
                   text, "核对疑问语调、短句间留白与第二句完整性。", mode="cross_lingual")
    yield Case("zh-calendar", "readings", "zh", "date leap_day time",
               "请在2028-02-29上午09:05核对记录。", "逐位核对年份，注意闰日和分钟。",
               reference="请在二零二八年二月二十九日上午九点零五分核对记录。")
    yield Case("zh-ratio", "readings", "zh", "percent decimal unit",
               "水箱只装了37.5%，请再加600mL。", "核对百分号的位置和升、毫升差别。",
               reference="水箱只装了百分之三十七点五，请再加六百毫升。")
    yield Case("en-ordinal", "readings", "en", "ordinal decimal unit",
               "The 21st jar weighs 2.5kg.", "Listen for the ordinal ending and the unit.",
               reference="The twenty-first jar weighs two point five kilograms.",
               variants=("two point five kilograms", "two and a half kilograms"))
    yield Case("zh-polyphone", "readings", "zh", "polyphone repeated",
               "银行门口排成一行的人，都说这条路能通行。", "依次核对行的读音为 háng、háng、xíng。")
    yield Case("ja-counter", "readings", "ja", "counter date",
               "四月一日に小さな箱を二つ届けます。", "日付と助数詞の読みを確認。")
    yield Case("ko-counter", "readings", "ko", "counter time",
               "오후 3시에 사과 4개와 연필 2자루를 가져오세요.", "시간과 수량을 세는 표현을 들어 보세요.")
    yield Case("en-id", "readings", "en", "digits repetition",
               "The spare key is in locker 440.", "Keep all three digits in order.",
               variants=("four four zero", "double four oh", "four hundred and forty"))
    yield Case("ja-en", "readings", "mul", "code_switch english",
               "画面の左にある Save as draft を押してください。", "检查按钮名称完整，日语前后衔接自然。",
               mode="cross_lingual")
    for key, language, dialect, text, instruction in (
        ("sc-tea", "zh", "sichuan", "你先坐到嘛，喝口茶再说，莫着急。", "请用四川话招呼客人。"),
        ("wu-morning", "wuu", "shanghai", "侬明朝有空伐？阿拉一道去买菜。", "请用上海话轻松地问朋友。"),
        ("ne-snow", "zh", "northeast", "外头下雪了，咱俩慢点儿走，别着急。", "请用东北话提醒同行的人。"),
    ):
        yield Case(key, "style", language, "dialect instruction", text,
                   "由当地听评员核对口音、用词和语气，记录具体地区。", mode="instruct2",
                   instruction=instruction, dialect=dialect)
    yield Case("zh-breath", "style", "zh", "tag breath pause",
               "再走一小段，[breath]就能看见山顶的灯了。", "留意“再走一小段”后的换气、停顿与衔接。",
               reference="再走一小段，就能看见山顶的灯了。")
    yield Case("en-hushed", "style", "en", "instruction soft",
               "The little owl is asleep behind the leaves.", "Check intelligibility at low intensity.",
               mode="instruct2", instruction="Speak softly as if you were guiding a visitor through a quiet garden.")
    yield Case("zh-dense", "joins", "zh", "long unpunctuated seam",
               "晨光穿过窗帘的时候我已经把画板搬到了院子里准备画下" +
               "还有".join(f"{place}的{thing}以及{end}的样子" for place, thing, end in trail) +
               "等到画纸上的颜色完全干透我才把这幅画放到桌上请朋友猜猜这一路我先看见了什么。",
               "无内部标点，核对词内断开、跳句和最后的问句。")
    yield Case("ja-travel", "joins", "ja", "long dialogue seam",
               "海辺の小さな駅に着くと、待合室には誰もいませんでした。窓の外で黄色い旗が風に揺れています。"
               "「次の電車はいつ来ますか」と聞くと、駅員さんは古い時計を見上げて、にっこり笑いました。"
               "遠くから踏切の音が聞こえて、白い電車がゆっくりとホームに入ってきました。",
               "听清引语、问句和结尾，观察音色漂移。", mode="cross_lingual")
    yield Case("ko-garden", "joins", "ko", "long enumeration seam",
               "아침에 문을 열고 마당으로 나가 보니 밤새 내린 비가 나뭇잎에 맺혀 있었어요. "
               "작은 화분은 창가에 놓고 큰 화분은 햇빛이 잘 드는 담장 옆으로 옮겼어요. "
               "잠시 뒤에 이웃이 찾아와서 함께 꽃을 심고 따뜻한 차를 마셨어요. "
               "해가 질 무렵에는 마당 가득 은은한 꽃향기가 퍼졌습니다.",
               "核对事件顺序、各句结尾和跨段节奏。", mode="cross_lingual")


def _json(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()


def _lines(rows):
    return b"".join(map(_json, rows))


def _decode(blob):
    return [decode_request(line) for line in blob.splitlines()]


def _require(ok):
    if not ok:
        raise ValueError("invalid case bundle or incomplete measurement")


def _voice(slot):
    return f"v{slot+1:03d}"


def _pairs(batch, pairs, *, stream):
    output = []
    for i, pair in enumerate(pairs):
        prefix = batch + ("-stream" if stream else "-offline")
        assets = {side: {"wav": f"{prefix}-{side}/{i:06d}.wav"} for side in listen.SIDES}
        output.append(dict(pair, **assets))
    return _lines(output)


def _bundle(voices, profile, seed):
    trials = list(cases(profile))
    _require(isinstance(voices, (list, tuple)) and 1 <= len(voices) <= len(trials))
    _require(type(seed) is int and 0 <= seed < 2**63)
    seen = set()
    for name in voices:
        _name(name, seen)
    _require(len({c.key for c in trials}) == len(trials))
    groups = {name: [] for name in BATCHES}
    for i, case in enumerate(trials):
        groups[case.batch].append((case, i))
    schedule, files, counts = [], {}, {}
    for batch, items in groups.items():
        orders, pairs = [], []
        for index, (case, i) in enumerate(items):
            slot = i % len(voices)
            alias = _voice(slot)
            order = dict(text=case.text, mode=case.mode, voice=voices[slot], stream=False,
                         speed=1., seed=(seed+4*i) % (2**63))
            opts = dict(mode=case.mode, voice=alias)
            if case.instruction:
                order["instruct_text"] = case.instruction
                opts["instruction"] = case.instruction
            if case.dialect:
                opts["dialect"] = case.dialect
            scoring = "asr" if batch in ASR else "variants" if case.variants else "manual"
            if case.variants:
                hint = "Examples of acceptable readings include " if case.language == "en" else "可接受的读法包括"
                opts["instruction"] = hint + " / ".join(case.variants)
            elif {"tag", "language_probe"}.intersection(case.focus.split()):
                opts["instruction"] = case.note
            reference = case.text if case.variants else case.reference or case.text
            size = len(tokens(reference, "char"))
            opts["length"] = "short" if size <= 20 else "medium" if size <= 80 else "long"
            validate_request(order, voices)
            _require(size and len(_json(order)) <= 65536)
            orders.append(order)
            pair = dict(id=case.key, language=case.language, prompt_wav=f"prompts/{alias}.wav",
                        reference=reference, listen=opts)
            if batch in ASR:
                pair["unit"] = "word" if case.language == "en" else "char"
            pairs.append(pair)
            schedule.append(dict(id=case.key, batch=batch, index=index, language=case.language, voice=alias,
                                 mode=case.mode, dialect=case.dialect, seed=order["seed"], focus=case.focus.split(),
                                 scoring=scoring, check=case.note, reading_example=case.reference or None,
                                 variants=case.variants, human_review_required=True))
        files[batch+".offline.jsonl"] = _lines(orders)
        files[batch+".stream.jsonl"] = _lines(dict(row, stream=True) for row in orders)
        files[batch+".pairs.jsonl"] = _pairs(batch, pairs, stream=False)
        files[batch+".stream-pairs.jsonl"] = _pairs(batch, pairs, stream=True)
        counts[batch] = dict(rows=len(items), languages=Counter(c.language for c, _ in items),
                             automatic_reread=batch in ASR)
    files["cases.jsonl"] = _lines(schedule)
    index = dict(schema=SCHEMA, profile=profile, seed=seed, rows=len(trials), voices=len(voices), batches=counts,
                 files={key: listen.digest(blob) for key, blob in files.items()},
                 scoring=Counter(row["scoring"] for row in schedule), quality_approved=False)
    files["index.json"] = _json(index)
    return files


@contextmanager
def _new_directory(path):
    with listen.publish(path) as stage:
        os.mkdir("result", 0o700, dir_fd=stage)
        with _directory("result", stage, private=True) as result:
            yield result


def _summary(files):
    info = decode_request(files["index.json"])
    info.pop("files")
    return dict(info, index_sha256=listen.digest(files["index.json"]))


def generate(output, voices, *, profile="quick", seed=17):
    """Publish an entire immutable input bundle. No source prompt is read or copied."""
    files = _bundle(voices, profile, seed)
    with _new_directory(output) as result:
        os.mkdir("prompts", 0o700, dir_fd=result)
        for name, data in files.items():
            listen.write(result, name, data)
    return _summary(files)


def _verified(directory, sha256):
    """Rebuild the complete versioned plan. Never use untrusted filenames from an index."""
    root = listen.external(directory)
    index = listen.read(root / "index.json", listen.MIB)
    _require(listen.digest(index) == sha256)
    info = decode_request(index)
    _require(info["schema"] == SCHEMA and type(info["voices"]) is int and 1 <= info["voices"] <= listen.MAX_ITEMS)
    slots = {}
    for batch in BATCHES:
        orders = _decode(listen.read(root / (batch+".offline.jsonl"), listen.MIB))
        pairs = _decode(listen.read(root / (batch+".pairs.jsonl"), listen.MIB))
        for order, pair in zip(orders, pairs, strict=True):
            slot = pair["listen"]["voice"]
            _require(slots.setdefault(slot, order["voice"]) == order["voice"])
    voices = [slots[_voice(i)] for i in range(info["voices"])]
    files = _bundle(voices, info["profile"], info["seed"])
    _require(files["index.json"] == index)
    for name, expected in files.items():
        _require(listen.read(root / name, listen.MIB) == expected)
    return files


def verify(directory, *, sha256):
    return _summary(_verified(directory, sha256))


class _InvalidPCM(Exception):
    pass


def _render(model, order):
    """Keep SDK output packets intact. At most one bounded utterance is buffered."""
    frames = []
    output = io.BytesIO()
    with closing(model.synthesize(**order)) as chunks, wave.open(output, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for chunk in chunks:
            if (not isinstance(chunk, bytes) or not chunk or len(chunk) % 2 or len(frames) >= 4097
                    or wav.tell()+len(chunk)//2 > RATE*300):
                raise _InvalidPCM
            wav.writeframesraw(chunk)
            frames.append(len(chunk)//2)
        if wav.tell() < RATE//2:
            raise _InvalidPCM
    raw = output.getvalue()
    try:
        listen.decode_wave(raw, False)
    except ValueError:
        raise _InvalidPCM from None
    return raw, frames


def capture(model, directory, batch, side, *, sha256):
    """Quality rerun with an already loaded local SDK instance. No retries or model loading."""
    _require(batch in BATCHES and side in listen.SIDES and model.sample_rate == RATE)
    root = listen.external(directory)
    files = _verified(root, sha256)
    rows = _decode(files[batch+".stream.jsonl"])
    pairs = _decode(files[batch+".stream-pairs.jsonl"])
    voices = frozenset(model.list_available_spks())
    requests = [validate_request(row, voices) for row in rows]
    errors, records = Counter(), []
    with _new_directory(root / f"{batch}-stream-{side}") as folder:
        for i, (order, pair) in enumerate(zip(requests, pairs, strict=True)):
            item = dict(index=i, id=pair["id"], error=None)
            try:
                raw, frames = _render(model, order)
            except _InvalidPCM:
                item["error"] = "invalid_pcm"
            except SpeechTokenLimit:
                item["error"] = "speech_token_limit"
            except Exception:
                # Never propagate backend messages into reports or drop failed rows.
                item["error"] = "synthesis_failed"
            else:
                listen.write(folder, f"{i:06d}.wav", raw)
                item.update(packet_frames=frames, wav_sha256=listen.digest(raw))
                del raw
            if item["error"]:
                errors[item["error"]] += 1
            records.append(item)
        summary = dict(schema=CAPTURE, index_sha256=sha256, batch=batch, side=side, scheduled=len(rows),
                       failed=errors.total(), errors=errors, quality_approved=False)
        report = _json(dict(summary, rows=records))
        listen.write(folder, "packets.json", report)
    return dict(summary, packets_sha256=listen.digest(report))


def attach(directory, batch, *, sha256, baseline_sha256, candidate_sha256):
    """Attach both sides' measured offsets to the frozen plan without altering its original files."""
    _require(batch in BATCHES)
    root = listen.external(directory)
    files = _verified(root, sha256)
    pairs = _decode(files[batch+".stream-pairs.jsonl"])
    singles = {}
    for side, expected in (("baseline", baseline_sha256), ("candidate", candidate_sha256)):
        data = listen.read(root / f"{batch}-stream-{side}" / "packets.json", listen.MIB)
        _require(listen.digest(data) == expected)
        report = decode_request(data)
        rows = report.pop("rows")
        _require(isinstance(rows, list) and len(rows) == len(pairs)
                 and type(report["failed"]) is int and report["quality_approved"] is False)
        _require(report == dict(schema=CAPTURE, index_sha256=sha256, batch=batch, side=side, scheduled=len(pairs),
                                failed=0, errors={}, quality_approved=False))
        singles[side] = 0
        for i, (row, pair) in enumerate(zip(rows, pairs, strict=True)):
            _require(row.keys() == {"error", "index", "id", "packet_frames", "wav_sha256"}
                     and row["error"] is None and type(row["index"]) is int and row["index"] == i and row["id"] == pair["id"])
            frames = row["packet_frames"]
            _require(isinstance(frames, list) and 1 <= len(frames) <= 4097
                     and all(type(n) is int and n > 0 for n in frames))
            raw = listen.read(root / pair[side]["wav"], 32*listen.MIB)
            _require(listen.digest(raw) == row["wav_sha256"])
            _, samples = listen.decode_wave(raw, False)
            _require(len(samples) == sum(frames) and len(samples) >= RATE//2)
            offset = 0
            seams = []
            for n in frames[:-1]:
                offset += n
                seams.append(offset)
            pair[side]["seams"] = seams
            singles[side] += int(not seams)
    result = _lines(pairs)
    with listen.publish(root / (batch+".measured.jsonl")) as folder:
        listen.write(folder, "result", result)
    return dict(schema=SCHEMA, batch=batch, pairs=len(pairs), single_packet=singles,
                manifest_sha256=listen.digest(result), quality_approved=False)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid arguments. See --help.\n")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    jobs = parser.add_subparsers(dest="job", required=True)
    make = jobs.add_parser("generate", allow_abbrev=False, help="create a new local bundle")
    make.add_argument("--profile", choices=PROFILES, default="quick")
    names = make.add_mutually_exclusive_group(required=True)
    names.add_argument("--voice", action="append", help="registered, authorized voice name, repeat per voice")
    names.add_argument("--voice-list", type=Path, help="private UTF-8 JSON array of authorized names")
    make.add_argument("--seed", type=int, default=17)
    make.add_argument("--output", type=Path, required=True)
    for step in ("verify", "attach"):
        cmd = jobs.add_parser(step, allow_abbrev=False)
        cmd.add_argument("directory", type=Path)
        cmd.add_argument("--sha256", required=True, help="independently saved index SHA-256")
        if step == "attach":
            cmd.add_argument("--batch", choices=BATCHES, required=True)
            for side in listen.SIDES:
                cmd.add_argument("--"+side+"-sha256", required=True, help="SDK capture report SHA-256")
    args = parser.parse_args(argv)
    try:
        if args.job == "generate":
            voices = args.voice or decode_request(listen.read(args.voice_list, 65536))
            report = generate(args.output, voices, profile=args.profile, seed=args.seed)
        elif args.job == "verify":
            report = verify(args.directory, sha256=args.sha256)
        else:
            report = attach(args.directory, args.batch, sha256=args.sha256, baseline_sha256=args.baseline_sha256,
                            candidate_sha256=args.candidate_sha256)
        print(_json(report).decode().strip())
        return 0
    except Exception:
        print("Check private inputs, packet counts, digests and new output paths.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
