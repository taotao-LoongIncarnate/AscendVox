"""Standalone Mandarin and English reading rules shared by SDK, server and client."""
import datetime
import re

TEXT_LANGUAGES = ("auto", "en", "zh", "en-GH", "en-NG")

# The order matters: the first extra speech control starts at 151646.
SPECIAL = (
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|endofprompt|>",
    "[breath]", "<strong>", "</strong>", "[noise]", "[laughter]", "[cough]",
    "[clucking]", "[accent]", "[quick_breath]", "<laughter>", "</laughter>",
    "[hissing]", "[sigh]", "[vocalized-noise]", "[lipsmack]", "[mn]",
)
ZH = re.compile(r"[\u4e00-\u9fff]")
CONTROLS = re.compile("|".join(map(re.escape, SPECIAL)))

_BAD = re.compile(r"[\x00\ud800-\udfff]")
_DIALECT = re.compile(r"[嘅喺佢咗唔冇啲嚟嗰乜嘢哋啱侬儂咩揾搵]|[粤粵]語|粤语|广东话|廣東話|方言|四川话|上海话|闽南话|啥子|咋个|曜日")
_LABEL = re.compile(
    r"(?:版本号?|[编編序]号|身份[证證](?:号码?)?|订单号?|邮编|工号|电话|卡号|帐号|账号|密码|验证码|"
    r"(?<![A-Za-z])(?:id|no\.?|sn|isbn|pin|tel|phone|code|v|ver\.?|version|build|model|"
    r"python|cosyvoice|qwen|http|api|sdk|pytorch|windows|ios|android|iphone))"
    r"(?:\s*[是为為]|\s+is)?[\s:=：#-]*$", re.I)
_PREV_GROUPS = re.compile(r"(?:\+?[0-9]{1,5}[ \t]+){1,5}$")
_IDENTIFIER = re.compile(
    r"(?<![\w/])(?:(?P<otp>OTP|one[- ]time (?:password|passcode|code)|verification code)|"
    r"(?P<phone>(?:mobile|phone|telephone) number)|"
    r"(?:bank )?account number|MoMo ID|(?:transaction|payment) (?:ID|reference)|"
    r"(?:tracking|order) (?:number|code|ID)(?: for (?:your|the) (?:parcel|order|shipment))?)"
    r"(?:[ \t]+is)?[ \t:#=]*$", re.I)
_DIAL = re.compile(r"(?<![\w/])(?:dial|tel|phone|call(?: us)?(?: at| on)?|USSD(?: code)?(?: is)?)[ \t:=]*$", re.I)
_DIGITS = "零一二三四五六七八九"
_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
_MONTHS = "January February March April May June July August September October November December".split()


def _en(n):
    """inflect-style cardinals, without importing a mutable engine per request."""
    if n < 20:
        return _SMALL[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _en(n % 10) if n % 10 else "")
    for scale, name in ((10**9, " billion"), (10**6, " million"), (1000, " thousand"), (100, " hundred")):
        if n >= scale:
            q, r = divmod(n, scale)
            return _en(q) + name + ((" and " if r < 100 else ", ") + _en(r) if r else "")


def _ordinal(n):
    if n >= 20:
        base = _TENS[n // 10]
        return base + "-" + _ordinal(n % 10) if n % 10 else base[:-1] + "ieth"
    return {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth",
            9: "ninth", 12: "twelfth"}.get(n, _en(n) + "th")


def _zh(n, initial=True):
    if n < 10:
        return _DIGITS[n]
    for scale, unit in ((10**8, "亿"), (10000, "万"), (1000, "千"), (100, "百"), (10, "十")):
        if n >= scale:
            q, r = divmod(n, scale)
            head = ("" if initial and n < 20 else _zh(q, initial)) + unit
            if not r:
                return head
            # 万/亿 are four-digit groups. Insert a single 零 across a gap.
            return head + ("零" if r < scale // 10 else "") + _zh(r, False)


def _digits(s, zh):
    return ("" if zh else " ").join((_DIGITS if zh else _SMALL)[int(c)] for c in s)


def _calendar(y, m, d, zh, suffix="日"):
    try:
        day = datetime.date(int(y or "2000"), int(m or 1), int(d or 1))
    except ValueError:
        return None
    if zh:
        return ((_digits(y, True) + "年" if y else "") + (_zh(day.month) + "月" if m else "")
                + (_zh(day.day) + suffix if d else ""))
    return _MONTHS[day.month - 1] + " " + _ordinal(day.day) + ", " + _en(day.year)


def _time(h, m, s, zh):
    h, m = int(h), int(m)
    if h > 23 or m > 59 or s and int(s) > 59:
        return None
    if zh:
        if not m and not s:
            return _zh(h) + "点整"
        return (_zh(h) + "点" + ("零" if 0 < m < 10 else "") + _zh(m) + "分"
                + (("零" if 0 < int(s) < 10 else "") + _zh(int(s)) + "秒" if s else ""))
    if s:
        return ", ".join(_en(n) + " " + unit + ("" if n == 1 else "s")
                         for n, unit in ((h, "hour"), (m, "minute"), (int(s), "second")))
    if not m:
        return "midnight" if not h else _en(h) + (" o'clock" if h <= 12 else " hundred")
    return _en(h) + (" oh " if m < 10 else " ") + _en(m)


# Case-sensitive. A '*' marks where the plural s belongs.
_UNITS = {
    "%": ("百分之", "percent"), "％": ("百分之", "percent"), "‰": ("千分之", "per mille"),
    "kg": ("千克", "kilogram*"), "g": ("克", "gram*"), "mg": ("毫克", "milligram*"),
    "km": ("千米", "kilometer*"), "m": ("米", "meter*"), "cm": ("厘米", "centimeter*"),
    "mm": ("毫米", "millimeter*"), "m²": ("平方米", "square meter*"), "m³": ("立方米", "cubic meter*"),
    "km/h": ("千米每小时", "kilometer* per hour"), "m/s": ("米每秒", "meter* per second"),
    "ms": ("毫秒", "millisecond*"), "s": ("秒", "second*"), "min": ("分钟", "minute*"),
    "h": ("小时", "hour*"), "L": ("升", "liter*"), "mL": ("毫升", "milliliter*"),
    "°C": ("摄氏度", "degree* Celsius"), "°F": ("华氏度", "degree* Fahrenheit"),
    "°": ("度", "degree*"), "W": ("瓦", "watt*"), "kW": ("千瓦", "kilowatt*"),
    "Hz": ("赫兹", "hertz"), "kHz": ("千赫兹", "kilohertz"), "MHz": ("兆赫兹", "megahertz"),
    "GHz": ("吉赫兹", "gigahertz"), "MB": ("兆字节", "megabyte*"), "GB": ("吉字节", "gigabyte*"),
}
for _alias, _key in {"℃": "°C", "℉": "°F", "ml": "mL"}.items():
    _UNITS[_alias] = _UNITS[_key]
_MONEY = {"$": ("美元", "dollar*", "cent*"), "€": ("欧元", "euro*", "cent*"),
          "£": ("英镑", "pound*", "pence"), "CNY": ("元", "yuan", "fen"),
          "₦": ("奈拉", "naira", "kobo"), "₵": ("塞地", "cedi*", "pesewa*")}
for _alias, _key in {"USD": "$", "EUR": "€", "GBP": "£", "RMB": "CNY", "¥": "CNY", "￥": "CNY",
                     "NGN": "₦", "GHS": "₵", "GH₵": "₵", "GH¢": "₵"}.items():
    _MONEY[_alias] = _MONEY[_key]


def _alternatives(keys):
    return "|".join(map(re.escape, sorted(keys, key=len, reverse=True)))


_CURRENCY = _alternatives(_MONEY)
_CN_MONEY = {"元": "CNY", "美元": "$", "欧元": "€", "英镑": "£"}
_SUFFIX = _alternatives({**_UNITS, **_MONEY})
_CN_SUFFIX = _alternatives(_CN_MONEY)
# First consume an entire identifier, including separators inside numbers. Parse
# only short, complete candidates. Never retry on a suffix of an opaque token.
_URL = r"(?i:https?://|ftp://|www\.)[^\s<>，。！？；、（）]+"
_CLAUSE = re.compile(rf"(?P<link>{_URL})|[。！？；，、\r\n]+|[!?,.;](?=\s|$|[\u4e00-\u9fff])")
_CHINESE_DATE = r"(?:(\d{4})年(?:(\d{1,2})月(?:(\d{1,2})([日号]))?)?|(\d{1,2})月(\d{1,2})([日号]))"
# Scan all decimal glyphs and adjacent mathematical signs as a unit. Only
# complete ASCII-digit values have a pronunciation rule. Never rewrite a
# positive-looking fragment inside a negative number, expression or identifier.
_SIGN = r"[+\-−＋－]"
_ATOM = r"A-Za-z\d_@#*./\\~$%％‰+¥￥£€₦₵¢°℃℉²³=&\-−＋－±×÷^√–"
# Consume the entire dial string before parsing cardinals. In particular
# "+233 220550123" has only two groups and a nine-digit subscriber number.
_GROUPED_ID = (r"(?:\+[0-9]{1,3}(?:[ \t]+|-)[0-9]{1,14}(?:(?:[ \t]+|-)[0-9]{1,14}){0,4}|"
               r"(?:[0-9]{2,5}[ \t]+){2,4}[0-9]{2,5}|0[0-9]{1,4}[ \t]+[0-9]{5,12})(?![A-Za-z\d_/])")
_LOCAL_PREFIX = r"(?i:NGN|GHS|GH₵|GH¢)|GHc"


def _scanner(currency):
    return re.compile(
        rf"(?P<opaque>{_URL}|{_GROUPED_ID})|(?P<date>{_CHINESE_DATE})|"
        rf"(?P<word>(?:{_SIGN}?(?:{currency})[ \t]+)?[{_ATOM}][{_ATOM},:]*"
        rf"(?:(?<=[0-9])(?:[ \t]+(?:{_SUFFIX})(?![A-Za-z\d_/])|[ \t]*(?:{_CN_SUFFIX})))?)")


_SCAN = _scanner(_CURRENCY)
_LOCAL_SCAN = _scanner(_LOCAL_PREFIX + "|" + _CURRENCY)
_VALUE = re.compile(
    rf"({_SIGN}?)(?:({_CURRENCY})[ \t]*)?({_SIGN}?)"
    r"([0-9]{1,3}(?:,[0-9]{3}){1,3}|0|[1-9][0-9]{0,8})(?:\.([0-9]{1,9}))?"
    rf"(?:[ \t]*({_SUFFIX}|{_CN_SUFFIX}))?")


def _money(code, whole, fraction, zh):
    unit, major, minor = _MONEY[code]
    if len(fraction) > 2 or (not zh and code in ("¥", "￥")):
        return None
    cents = int(fraction.ljust(2, "0"))
    if not zh:
        result = _en(whole) + " " + major.replace("*", "" if whole == 1 else "s")
        if cents:
            name = "penny" if cents == 1 and minor == "pence" else minor.replace("*", "" if cents == 1 else "s")
            if not whole and minor in ("kobo", "pesewa*"):
                return _en(cents) + " " + name
            result += " and " + _en(cents) + " " + name
        return result
    if unit != "元":
        return _zh(whole) + ("点" + _digits(fraction, True) if cents else "") + unit
    jiao, fen = divmod(cents, 10)
    return ((_zh(whole) + "元" if whole or not cents else "") + (_zh(jiao) + "角" if jiao else "")
            + (("零" if whole and not jiao else "") + _zh(fen) + "分" if fen else ""))


def _number(value, zh):
    if value.isdecimal() and value.isascii():
        if len(value) > 9 or (len(value) > 1 and value.startswith("0")):
            return None
        return _zh(int(value)) if zh else _en(int(value))
    date = re.fullmatch(r"([0-9]{4})([-/])([0-9]{1,2})\2([0-9]{1,2})", value)
    if date:
        return _calendar(date[1], date[3], date[4], zh)
    clock = re.fullmatch(r"([0-9]{1,2}):([0-9]{2})(?::([0-9]{2}))?", value)
    if clock:
        return _time(*clock.groups(), zh)
    ordinal = re.fullmatch(r"([1-9][0-9]?)(st|nd|rd|th)", value)
    if ordinal and not zh:
        word = _ordinal(int(ordinal[1]))
        return word if word.endswith(ordinal[2]) else None
    match = _VALUE.fullmatch(value)
    if not match:
        return None
    sign, prefix, second_sign, integer, frac, unit = match.groups("")
    if unit in _CN_MONEY:
        if prefix and _MONEY[prefix][0] != unit:
            return None
        prefix, unit = _CN_MONEY[unit], ""
    if sign and second_sign or prefix and unit:
        return None
    sign = sign or second_sign
    if sign:
        sign = ("负" if zh else "minus ") if sign in "-−－" else ("正" if zh else "plus ")
    n = int(integer.replace(",", ""))
    if prefix or unit in _MONEY:
        result = _money(prefix or unit, n, frac, zh)
        return sign + result if result else None
    word = _zh(n) if zh else _en(n)
    if frac:
        word += ("点" if zh else " point ") + _digits(frac, zh)
    if not unit:
        return sign + word
    name, en = _UNITS[unit]
    if not zh:
        return sign + word + " " + en.replace("*", "" if n == 1 and not frac else "s")
    if unit in ("%", "％", "‰"):
        return sign + name + word
    return sign + word + name


def _dial(value):
    if re.fullmatch(r"\*[0-9]{2,6}(?:\*[0-9]{1,8}){0,4}#", value):
        return "star " + " star ".join(_digits(g, False) for g in value[1:-1].split("*")) + " hash"
    number = re.sub(r"[ \t-]", "", value)
    if re.fullmatch(r"\+?[0-9]{7,15}", number) and re.fullmatch(r"\+?[0-9]+(?:[ \t-]+[0-9]+)*", value):
        # Preserve the caller's pauses. Split long repeated runs, which
        # are particularly prone to dropped digits in free synthesis.
        groups = re.split(r"[ \t-]+", value.lstrip("+"))
        chunks = []
        for group in groups:
            while len(group) >= 4 and len(set(group[:4])) == 1:
                chunks.append(group[:2])
                group = group[2:]
            chunks.append(group)
        return ("plus " if number.startswith("+") else "") + ", ".join(_digits(g, False) for g in chunks)
    return value


def _identifier(value, label):
    """Only expand explicitly labelled codes. Never convert a leading zero to a cardinal."""
    if label["otp"]:
        return _digits(value, False) if re.fullmatch(r"[0-9]{4,10}", value) else value
    if label["phone"]:
        return _dial(value)
    return _reference(value)


def _reference(value):
    code = re.fullmatch(r"(?:([A-Z]{1,4})-?)?([0-9]{4,18})", value)
    if not code:
        return value
    return (" ".join(code[1]) + " " if code[1] else "") + _digits(code[2], False)


# Day-first dates and local phone lengths need a deliberate market choice.
# Never guess the country from a person's name, currency or reference audio.
_LOCAL_CONTACT = re.compile(r"(?<![\w/])(?:to|on|or|sms|whatsapp|contact|mobile|recipient|momo number)"
                            r"(?:[ \t]+is)?[ \t:=]*$", re.I)
_LOCAL_CODE = re.compile(
    r"(?<![\w/])(?:(?P<short>PIN|OTP|verification code)|"
    r"(?P<account>(?:bank )?(?:account|acct\.?|a/c) (?:number|no\.?))|"
    r"(?:payment |transaction |order )?ref\.?|transaction ID|MoMo ID)"
    r"(?:[ \t]+is)?[ \t:#=]*$", re.I)
_LOCAL_PRICE = re.compile(
    rf"(?P<sign>{_SIGN}?)(?P<code>{_LOCAL_PREFIX}|₦|₵)[ \t]*(?P<amount>[0-9].*)")
_MOBILE = {"en-NG": r"0(?:7[01]|8[01]|9[01])[0-9]{8}", "en-GH": r"0[235][0-9]{8}"}


def _local_reading(value, before, language):
    label = _LOCAL_CODE.search(before)
    if label:
        if label["short"] or label["account"]:
            groups = re.split(r"[ \t]+|-", value)
            digits = "".join(groups)
            limit = 10 if label["short"] else 18
            if 4 <= len(digits) <= limit and all(i.isascii() and i.isdecimal() for i in groups):
                return ", ".join(_digits(i, False) for i in groups)
            return value
        return _reference(value)
    if value.startswith("*") and (_DIAL.search(before) or re.search(r"(?i)(?<!\w)(?:enter|key in|press)$", before)):
        if re.fullmatch(r"\*[0-9]{2,6}(?:\*[0-9]{1,11}){0,4}#", value):
            return "star " + " star ".join(_digits(g, False) for g in value[1:-1].split("*")) + " hash"
        return value
    if _LOCAL_CONTACT.search(before) or _DIAL.search(before):
        digits = re.sub(r"[ \t-]", "", value)
        if re.fullmatch(_MOBILE[language], digits):
            if digits == value:
                value = " ".join((digits[:-7], digits[-7:-4], digits[-4:]))
            return _dial(value)
    return None


def _local_number(value):
    date = re.fullmatch(r"([0-9]{1,2})([-/])([0-9]{1,2})\2([1-9][0-9]{3})", value)
    if date:
        try:
            day = datetime.date(int(date[4]), int(date[3]), int(date[1]))
        except ValueError:
            return value
        return "the " + _ordinal(day.day) + " of " + _MONTHS[day.month - 1] + ", " + _en(day.year)
    price = _LOCAL_PRICE.fullmatch(value)
    if price:
        code = price["code"].upper()
        if code == "GHC":  # Only the mixed-case shorthand GHc matched above.
            code = "GHS"
        amount = price["amount"]
        short = re.fullmatch(r"([1-9][0-9]{0,5}|0)(?:\.([0-9]{1,2}))?[kK]", amount)
        if short:
            amount = str(1000 * int(short[1]) + int((short[2] or "").ljust(3, "0")))
        return _number(price["sign"] + code + amount, False)
    return _number(value, False)


def _clause(text, zh, *, local=None):
    def read(m):
        token = m.group()
        if len(token) > 64 or not any("0" <= c <= "9" for c in token):
            return token
        # Ignore model controls only in the bounded context, never remove them
        # from the spoken stream. Keep all groups of a labelled number opaque.
        left = CONTROLS.sub("", text[max(0, m.start()-80):m.start()])
        before = left.rstrip()
        after = CONTROLS.sub("", text[m.end():m.end()+40]).lstrip()
        value = token[:-1] if token[-1] in ".,:" else token
        if local:
            reading = _local_reading(value, before, local)
            if reading is not None:
                return reading + token[len(value):]
        if not zh and (label := _IDENTIFIER.search(before)):
            return _identifier(value, label) + token[len(value):]
        if not zh and _DIAL.search(before) and (value.startswith(("*", "+")) or
                                               re.fullmatch(r"[0-9][0-9 \t-]{6,}", value)):
            return _dial(value) + token[len(value):]
        if m["opaque"]:
            return token
        previous = _PREV_GROUPS.search(left) if re.fullmatch("[0-9]{2,5}", value) else None
        if (_LABEL.search(before) or after.startswith("版")
                or previous and _LABEL.search(left[:previous.start()])):
            return token
        if m["date"]:
            if any(c.isdecimal() and not c.isascii() for c in token):
                return token
            y, month, day, suffix, m2, d2, s2 = re.fullmatch(_CHINESE_DATE, token).groups()
            return _calendar(y, month or m2, day or d2, True, suffix or s2) or token
        result = _local_number(value) if local else _number(value, zh)
        if result is None:
            return token
        if (zh and value.startswith("2") and not before.endswith("第")
                and re.match(r"二(?:[个张本辆只位天岁斤人件元克米名份种间台]|小时|千克|分钟)", result + after[:2])):
            result = "两" + result[1:]
        return result + token[len(value):]

    text = (_LOCAL_SCAN if local else _SCAN).sub(read, text)
    if zh:
        text = re.sub(r"[ \t]+", lambda m: " " if m.start() and m.end() < len(text)
                      and text[m.start()-1].isascii() and text[m.end()].isascii() else "", text)
        text = re.sub(r"\.(?=$|[\u4e00-\u9fff])", "。", text)
        text = text.translate(str.maketrans("", "", "（）【】" + chr(96))).replace("——", " ")
        text = re.sub(r"(?<=[\u4e00-\u9fff])[²³]", lambda m: "平方" if m.group() == "²" else "立方", text)
    return text


def _validate(text):
    if not isinstance(text, str) or len(text) > 1_000_000 or _BAD.search(text):
        raise ValueError("expected Unicode text up to one million characters")


def _bypass(text, language):
    if language == "raw" or ("<|" in text and "|>" in text):
        return True
    return language == "auto" and (_DIALECT.search(text) or any(
        c.isalpha() and not c.isascii() and not "\u4e00" <= c <= "\u9fff" for c in text))


def normalize(text, *, language="auto"):
    """Normalize a prompt or target without inventing final punctuation."""
    _validate(text)
    if language != "raw" and language not in TEXT_LANGUAGES:
        raise ValueError("expected language auto, zh, en, en-GH, en-NG or raw")
    if _bypass(text, language):
        return text
    return _normalize(text, language)


def _normalize(text, language):
    text = text.strip()
    zh = language == "zh" or (language == "auto" and ZH.search(text))
    if zh and text.endswith(("，", ",", "、")):
        text = text.rstrip("，,、") + "。"
    if not zh:
        return _clause(text, False, local=language if language in _MOBILE else None)
    parts, start = [], 0
    for match in _CLAUSE.finditer(text + "\n"):
        part = text[start:match.start() if match["link"] else match.end()]
        # Control names are not English prose. A clause consisting of numbers
        # and recognized units inside controls still inherits Mandarin.
        local = language == "zh" or ZH.search(part) or all(
            word in _UNITS or word in _MONEY for word in re.findall("°?[a-zA-Z]+", CONTROLS.sub("", part)))
        parts.append(_clause(part, local))
        if match["link"]:
            parts.append(match["link"])
        start = match.end()
    return "".join(parts)


def preview_text(text, *, text_language="auto"):
    """Return the standard reading before any voice, dictionary, or model-specific processing."""
    if text_language not in TEXT_LANGUAGES:
        raise ValueError("invalid_text_language")
    return normalize(text, language=text_language)
