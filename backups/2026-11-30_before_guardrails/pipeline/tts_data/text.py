"""Text: transcript cleanup, Whisper-loop flag, filler words, and every way a number or symbol may have been said.

06 lets MMS choose, for each number, the reading that fits the audio best (readings()), so that the training text
says what the speaker said: 2024 -> "ikki ming yigirma to'rt", 5-sinf -> "beshinchi sinf", 5ta -> "beshta",
2,5 -> "ikki butun besh" / "ikki yarim", 10-15 -> "o'ndan o'n beshgacha", 5% -> "besh foiz", $100 -> "yuz dollar".
"""
import re

APOSTROPHES = "'‘’ʻʼ`"
APOS = str.maketrans({ch: "'" for ch in "‘’ʻʼ`"})


def clean(text):
    """One space between words; 'bo 'ladi' -> 'bo'ladi' (the ASR sometimes puts a space before the apostrophe)."""
    return re.sub(rf"(?<=\w) +(?=[{APOSTROPHES}]\w)", "", " ".join(text.split()))


def is_loop(text, max_repeats):
    """A word or phrase (up to 4 words) said more than max_repeats times in a row ('shu shu shu shu'), or one sound
    repeated into a long run ("O'o'o'o'o'o'o"): Whisper stuck in a loop, or a stutter."""
    if re.search(rf"([^\W\d_]{{1,2}}[{APOSTROPHES}-]?)\1{{5,}}", text, re.IGNORECASE):
        return True
    words = [w for w in (w.strip(".,!?…:;\"«»“”()[]-").lower() for w in text.split()) if w]
    for n in range(1, 5):
        for i in range(len(words) - n * (max_repeats + 1) + 1):
            unit = words[i:i + n]
            if all(words[i + r * n:i + (r + 1) * n] == unit for r in range(1, max_repeats + 1)):
                return True
    return False


# ------------------------------------------------------------------------------------------------- fillers
FILLER = re.compile(r"(?:h+m+|x+m+|m{2,}|m+h+m+|a+(?:-a+)+|a{3,}|e+(?:-e+)*h*|u+h+m*|u+m+|u{3,}|a+ha+)", re.I)
PUNCT = ".,!?…:;\"«»“”()[]—–-"


def fillers(text):
    """The filler words written in the text (hm, mhm, a-a, ee, mmm, um, uh, aha)."""
    return [t for t in text.split() if (core := t.strip(PUNCT)) and FILLER.fullmatch(core)]


# what is left that a TTS front end can't read: anything but Latin letters, apostrophes and punctuation
UNREADABLE = re.compile(r"[^A-Za-z'‘’ʻʼ`\s.,!?…:;\"«»“”()\[\]\-–—]")

# ------------------------------------------------------------------------------------------------- numbers as words
ONES = ["nol", "bir", "ikki", "uch", "to'rt", "besh", "olti", "yetti", "sakkiz", "to'qqiz"]
TENS = ["", "o'n", "yigirma", "o'ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "to'qson"]
DEN = {1: "o'ndan", 2: "yuzdan", 3: "mingdan"}
CUR = {"$": "dollar", "€": "yevro", "₽": "rubl", "£": "funt", "%": "foiz"}
SYM = {"+": ["plyus"], "=": ["teng"], "&": ["va", "end"], "№": ["raqam", "nomer"], "°": ["daraja", "gradus"],
       "%": ["foiz", "protsent"]}


def cardinal(n, one=False):
    """2024 -> "ikki ming yigirma to'rt"; one=True says "bir yuz", "bir ming" instead of "yuz", "ming"."""
    if n < 10:
        return ONES[n]
    if n < 100:
        return " ".join(w for w in (TENS[n // 10], ONES[n % 10] if n % 10 else "") if w)
    if n < 1000:
        head = ("bir yuz" if one else "yuz") if n // 100 == 1 else f"{ONES[n // 100]} yuz"
        return head + (f" {cardinal(n % 100)}" if n % 100 else "")
    for size, name in [(10**9, "milliard"), (10**6, "million"), (1000, "ming")]:
        if n >= size:
            q = n // size
            head = (f"bir {name}" if one else name) if (q == 1 and size == 1000) else f"{cardinal(q, one)} {name}"
            return head + (f" {cardinal(n % size, one)}" if n % size else "")


def ordinal(words):
    """"ikki" -> "ikkinchi", "to'qson" -> "to'qsoninchi"."""
    return words + ("nchi" if words[-1] in "aeiou" else "inchi")


def attach(words, suffix):
    """"besh" + "ta" -> "beshta"; "ellik" + "ga" -> "ellikka"; "qirq" + "gacha" -> "qirqqacha"."""
    if suffix[:1].lower() == "g" and words[-1] in "kq":
        suffix = words[-1] + suffix[1:]
    return words + suffix


def numbers(s):
    """The readings of a number written as digits, maybe in groups ("10 000")."""
    groups = s.split()
    digits = "".join(groups)
    if len(digits) > 12 or (len(digits) > 1 and digits[0] == "0"):
        return [" ".join(ONES[int(d)] for d in digits)]       # a code or a phone number: digit by digit
    v = int(digits)
    out = [cardinal(v), cardinal(v, one=True)]
    if len(groups) > 1 and not any(g[0] == "0" for g in groups[1:]):
        out.append(" ".join(cardinal(int(g)) for g in groups))   # "2 100": maybe two numbers
    return list(dict.fromkeys(out))


def decimals(n, sep, d):
    out = []
    for r in numbers(n):
        out += [f"{r} butun {cardinal(int(d))}", f"{r} {cardinal(int(d))}"]
        if len(d) in DEN:
            out.append(f"{r} butun {DEN[len(d)]} {cardinal(int(d))}")
        if d == "5":
            out.append(f"{r} yarim")
        out.append(f"{r} {'nuqta' if sep == '.' else 'vergul'} {cardinal(int(d))}")
    return out


W = r"[^\W\d_]+(?:['ʻʼ‘’][^\W\d_]*)*"                         # a word, maybe with apostrophes (o'n, yil)
N = r"\d{1,3}(?:[   ]\d{3})+|\d+"            # 10 000 (space or no-break space), or plain digits
EXPR = re.compile(
    rf"(?P<cur>[$€₽£])\s?(?P<cn>{N})(?:(?P<cs>[.,])(?P<cd>\d+))?"
    rf"|(?P<pn>{N})(?:(?P<ps>[.,])(?P<pd>\d+))?\s?(?P<pc>[$€₽£%])"
    rf"|(?P<h>\d{{1,2}}):(?P<m>\d\d)\b"
    rf"|(?P<ra>\d+)\s?[-–—]\s?(?P<rb>\d+)(?:-(?P<rw>{W}))?"
    rf"|(?P<on>\d+)-(?P<ow>{W})"
    rf"|(?P<dn>{N})(?P<ds>[.,])(?P<dd>\d+)"
    rf"|(?P<gn>{N})(?P<gw>{W})"
    rf"|(?P<n>{N})"
    rf"|(?P<sym>[+=&№°%])")


def readings(m):
    """Every way the number or symbol of match m may have been said."""
    g = m.groupdict()
    if g["cur"]:
        rs = decimals(g["cn"], g["cs"], g["cd"]) if g["cs"] else numbers(g["cn"])
        return [f"{r} {CUR[g['cur']]}" for r in rs]
    if g["pc"]:
        rs = decimals(g["pn"], g["ps"], g["pd"]) if g["ps"] else numbers(g["pn"])
        words = SYM["%"] if g["pc"] == "%" else [CUR[g["pc"]]]
        return [f"{r} {w}" for r in rs for w in words]
    if g["h"]:
        h, mm = int(g["h"]), int(g["m"])
        return [f"{cardinal(h)} {cardinal(mm)}"] if mm else [cardinal(h), f"{cardinal(h)} nol nol"]
    if g["ra"]:
        a, b, w = int(g["ra"]), int(g["rb"]), g["rw"]
        if w:
            return [f"{ordinal(cardinal(a))} {ordinal(cardinal(b))} {w}", f"{cardinal(a)} {ordinal(cardinal(b))} {w}",
                    f"{cardinal(a)} {cardinal(b)} {w}"]
        return [f"{cardinal(a)} {cardinal(b)}", f"{attach(cardinal(a), 'dan')} {attach(cardinal(b), 'gacha')}",
                f"{cardinal(a)} {attach(cardinal(b), 'gacha')}"]
    if g["on"]:
        w = g["ow"]
        mark = re.fullmatch(r"(?:i?n)?chi((?:si)?(?:ning|ni|ga|da|dan|lar)?)", w, re.I)   # 2-chi, 5-inchi, 3-chisi
        if mark:
            return [ordinal(r) + mark.group(1) for r in numbers(g["on"])]
        return [x for r in numbers(g["on"]) for x in (f"{ordinal(r)} {w}", f"{r} {w}", attach(r, w))]
    if g["dd"]:
        return decimals(g["dn"], g["ds"], g["dd"])
    if g["gw"]:
        return [x for r in numbers(g["gn"]) for x in (attach(r, g["gw"]), f"{ordinal(r)} {g['gw']}", f"{r} {g['gw']}")]
    if g["n"]:
        return numbers(g["n"])
    return SYM[g["sym"]]


def render(text, ms, cands, pick):
    """text with every match of ms replaced by its picked reading; a reading that starts a sentence gets a capital."""
    out, pos = [], 0
    for m, cs, k in zip(ms, cands, pick):
        rep, before = cs[k], text[:m.start()].rstrip()
        if not before or before[-1] in ".!?…":
            rep = rep[:1].upper() + rep[1:]
        out += [text[pos:m.start()], rep]
        pos = m.end()
    out.append(text[pos:])
    return re.sub(r"\s+", " ", "".join(out)).strip()
