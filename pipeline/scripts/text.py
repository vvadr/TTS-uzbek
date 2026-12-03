"""
Text helpers:

    - clean()      tidies a transcript
    - is_loop()    spots Whisper stuck in a loop ("shu shu shu shu")
    - fillers()    finds filler words ("eee", "hm", "mhm")
    - readings()   every way a number or symbol may have been said

How numbers become words (step 06):
    A number in a transcript can be read in several ways. readings() lists all of them, and step 06 lets MMS
    listen to the audio and keep the one that fits best, so the training text says what the speaker really said:
        2024    -> "ikki ming yigirma to'rt"
        5-sinf  -> "beshinchi sinf"
        5ta     -> "beshta"
        2,5     -> "ikki butun besh" or "ikki yarim"
        10-15   -> "o'ndan o'n beshgacha"
        5%      -> "besh foiz"
        $100    -> "yuz dollar"
"""

import re


# ======================================================================================================================
# Cleaning, loops, fillers
# ======================================================================================================================

# Every apostrophe-like character: '  ‘ (‘)  ’ (’)  ʻ (ʻ)  ʼ (ʼ)  `
APOSTROPHES = "'‘’ʻʼ`"

# A translation table that turns all of them, except the plain ', into the plain '.
APOS = str.maketrans({character: "'" for character in "‘’ʻʼ`"})


def clean(text):
    """
    Tidies a transcript:
        - exactly one space between words
        - "bo 'ladi" -> "bo'ladi" (the ASR sometimes puts a space before the apostrophe)
    """
    one_space = " ".join(text.split())

    # Remove the spaces between a letter and an apostrophe that is followed by a letter.
    return re.sub(rf"(?<=\w) +(?=[{APOSTROPHES}]\w)", "", one_space)


# The punctuation stripped from a word before words are compared: . , ! ? … : ; " « » “ ” ( ) [ ] -
LOOP_PUNCTUATION = ".,!?…:;\"\xab\xbb“”()[]-"


def is_loop(text, max_repeats):
    """
    True when Whisper seems stuck in a loop (or the speaker stutters):
        - a word or a phrase of up to 4 words said more than max_repeats times in a row ("shu shu shu shu"), or
        - one sound repeated into a long run ("O'o'o'o'o'o'o").
    """
    # One sound (1-2 letters, maybe with an apostrophe or a dash) repeated 6 or more times.
    if re.search(rf"([^\W\d_]{{1,2}}[{APOSTROPHES}-]?)\1{{5,}}", text, re.IGNORECASE):
        return True

    # The words, without punctuation, in lower case.
    words = []
    for word in text.split():
        word = word.strip(LOOP_PUNCTUATION).lower()
        if word:
            words.append(word)

    # Try units of 1, 2, 3 and 4 words.
    for unit_length in range(1, 5):
        last_start = len(words) - unit_length * (max_repeats + 1)

        for start in range(last_start + 1):
            unit = words[start:start + unit_length]

            # Is the unit repeated max_repeats more times right after itself?
            repeated = True
            for repeat in range(1, max_repeats + 1):
                next_start = start + repeat * unit_length
                if words[next_start:next_start + unit_length] != unit:
                    repeated = False
                    break

            if repeated:
                return True

    return False


# A filler word: hm, hmm, xm, mm, mhm, a-a, aaa, e, eee, e-e, eh, uh, uhm, um, uuu, aha.
FILLER = re.compile(r"(?:h+m+|x+m+|m{2,}|m+h+m+|a+(?:-a+)+|a{3,}|e+(?:-e+)*h*|u+h+m*|u+m+|u{3,}|a+ha+)", re.I)

# The punctuation around a word: . , ! ? … : ; " « » “ ” ( ) [ ] — – -
PUNCT = ".,!?…:;\"\xab\xbb“”()[]—–-"


def fillers(text):
    """The filler words written in the text (with their punctuation), e.g. ["Eee,", "hm."]."""
    found = []

    for token in text.split():
        core = token.strip(PUNCT)
        if core and FILLER.fullmatch(core):
            found.append(token)

    return found


# A character a TTS front end can't read: anything but Latin letters, apostrophes, spaces and punctuation.
UNREADABLE = re.compile(r"[^A-Za-z'‘’ʻʼ`\s.,!?…:;\"\xab\xbb“”()\[\]\-–—]")


# ======================================================================================================================
# Numbers as Uzbek words
# ======================================================================================================================

ONES = ["nol", "bir", "ikki", "uch", "to'rt", "besh", "olti", "yetti", "sakkiz", "to'qqiz"]
TENS = ["", "o'n", "yigirma", "o'ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "to'qson"]

# How the part after the decimal point is read: 2,5 = "ikki butun o'ndan besh"; 2,05 = "... yuzdan besh"; ...
DEN = {1: "o'ndan", 2: "yuzdan", 3: "mingdan"}

# Currencies (and %) written next to a number.
CUR = {"$": "dollar", "€": "yevro", "₽": "rubl", "£": "funt", "%": "foiz"}

# Symbols, and how each may be said.
SYM = {
    "+": ["plyus"],
    "=": ["teng"],
    "&": ["va", "end"],
    "№": ["raqam", "nomer"],
    "°": ["daraja", "gradus"],
    "%": ["foiz", "protsent"],
}


def cardinal(n, one=False):
    """
    A whole number in words: 2024 -> "ikki ming yigirma to'rt".
    one=True says "bir yuz", "bir ming" instead of just "yuz", "ming".
    """
    if n < 10:
        return ONES[n]

    if n < 100:
        tens = TENS[n // 10]
        if n % 10:
            return f"{tens} {ONES[n % 10]}"
        return tens

    if n < 1000:
        hundreds = n // 100
        if hundreds == 1:
            head = "bir yuz" if one else "yuz"
        else:
            head = f"{ONES[hundreds]} yuz"

        rest = n % 100
        if rest:
            return f"{head} {cardinal(rest)}"
        return head

    for size, name in [(10**9, "milliard"), (10**6, "million"), (1000, "ming")]:
        if n >= size:
            how_many = n // size

            if how_many == 1 and size == 1000:
                head = f"bir {name}" if one else name
            else:
                head = f"{cardinal(how_many, one)} {name}"

            rest = n % size
            if rest:
                return f"{head} {cardinal(rest, one)}"
            return head


def ordinal(words):
    """A number in words as an ordinal: "ikki" -> "ikkinchi", "to'qson" -> "to'qsoninchi"."""
    if words[-1] in "aeiou":
        return words + "nchi"
    return words + "inchi"


def attach(words, suffix):
    """
    Adds a suffix to a number in words: "besh" + "ta" -> "beshta".
    After k or q, a suffix starting with g starts with that letter instead: "ellik" + "ga" -> "ellikka".
    """
    if suffix[:1].lower() == "g" and words[-1] in "kq":
        suffix = words[-1] + suffix[1:]
    return words + suffix


def numbers(written):
    """Every reading of a number written as digits, maybe in groups ("10 000")."""
    groups = written.split()
    digits = "".join(groups)

    # A very long number, or one starting with 0, is a code or a phone number: read digit by digit.
    if len(digits) > 12 or (len(digits) > 1 and digits[0] == "0"):
        return [" ".join(ONES[int(digit)] for digit in digits)]

    value = int(digits)
    found = [cardinal(value), cardinal(value, one=True)]

    # "2 100" may also be two numbers: "ikki yuz".
    if len(groups) > 1 and not any(group[0] == "0" for group in groups[1:]):
        found.append(" ".join(cardinal(int(group)) for group in groups))

    # The same reading only once, in the same order.
    return list(dict.fromkeys(found))


def decimals(whole, separator, decimal_digits):
    """Every reading of a decimal number: whole part, "," or ".", and the digits after it."""
    found = []
    after = cardinal(int(decimal_digits))

    for whole_words in numbers(whole):
        found.append(f"{whole_words} butun {after}")
        found.append(f"{whole_words} {after}")

        if len(decimal_digits) in DEN:
            found.append(f"{whole_words} butun {DEN[len(decimal_digits)]} {after}")

        if decimal_digits == "5":
            found.append(f"{whole_words} yarim")

        if separator == ".":
            found.append(f"{whole_words} nuqta {after}")
        else:
            found.append(f"{whole_words} vergul {after}")

    return found


# A word, maybe with apostrophes inside (o'n, yil).
W = r"[^\W\d_]+(?:['ʻʼ‘’][^\W\d_]*)*"

# A number: 10 000 (with a space, a no-break space \xa0 or a narrow no-break space   between the groups),
# or plain digits.
N = r"\d{1,3}(?:[ \xa0 ]\d{3})+|\d+"

# Everything in a text that is a number or a symbol. The named groups say which kind it is:
EXPR = re.compile(
    rf"(?P<cur>[$€₽£])\s?(?P<cn>{N})(?:(?P<cs>[.,])(?P<cd>\d+))?"         # a currency before the number: $100
    rf"|(?P<pn>{N})(?:(?P<ps>[.,])(?P<pd>\d+))?\s?(?P<pc>[$€₽£%])"        # a currency or % after it: 100$, 5%
    rf"|(?P<h>\d{{1,2}}):(?P<m>\d\d)\b"                                    # a time: 10:30
    rf"|(?P<ra>\d+)\s?[-–—]\s?(?P<rb>\d+)(?:-(?P<rw>{W}))?"               # a range: 10-15, 5-6-sinf
    rf"|(?P<on>\d+)-(?P<ow>{W})"                                           # a number with a dash and a word: 5-sinf
    rf"|(?P<dn>{N})(?P<ds>[.,])(?P<dd>\d+)"                                # a decimal: 2,5
    rf"|(?P<gn>{N})(?P<gw>{W})"                                            # a number with a suffix: 5ta
    rf"|(?P<n>{N})"                                                        # a plain number: 2024
    rf"|(?P<sym>[+=&№°%])"                                                 # a symbol
)


def readings(match):
    """Every way the number or symbol that `match` (from EXPR) found may have been said."""
    groups = match.groupdict()

    # A currency before the number: $100 -> "yuz dollar".
    if groups["cur"]:
        if groups["cs"]:
            spoken = decimals(groups["cn"], groups["cs"], groups["cd"])
        else:
            spoken = numbers(groups["cn"])
        return [f"{words} {CUR[groups['cur']]}" for words in spoken]

    # A currency or % after the number: 5% -> "besh foiz" / "besh protsent".
    if groups["pc"]:
        if groups["ps"]:
            spoken = decimals(groups["pn"], groups["ps"], groups["pd"])
        else:
            spoken = numbers(groups["pn"])

        if groups["pc"] == "%":
            unit_words = SYM["%"]
        else:
            unit_words = [CUR[groups["pc"]]]

        return [f"{words} {unit}" for words in spoken for unit in unit_words]

    # A time: 10:30 -> "o'n o'ttiz"; 10:00 -> "o'n" or "o'n nol nol".
    if groups["h"]:
        hours = int(groups["h"])
        minutes = int(groups["m"])
        if minutes:
            return [f"{cardinal(hours)} {cardinal(minutes)}"]
        return [cardinal(hours), f"{cardinal(hours)} nol nol"]

    # A range: 10-15 -> "o'n o'n besh", "o'ndan o'n beshgacha", "o'n o'n beshgacha"; 5-6-sinf -> "beshinchi oltinchi sinf".
    if groups["ra"]:
        first = int(groups["ra"])
        second = int(groups["rb"])
        word = groups["rw"]

        if word:
            return [
                f"{ordinal(cardinal(first))} {ordinal(cardinal(second))} {word}",
                f"{cardinal(first)} {ordinal(cardinal(second))} {word}",
                f"{cardinal(first)} {cardinal(second)} {word}",
            ]

        return [
            f"{cardinal(first)} {cardinal(second)}",
            f"{attach(cardinal(first), 'dan')} {attach(cardinal(second), 'gacha')}",
            f"{cardinal(first)} {attach(cardinal(second), 'gacha')}",
        ]

    # A number, a dash and a word: 5-sinf -> "beshinchi sinf"; 2-chi / 5-inchi / 3-chisi -> "ikkinchi" ...
    if groups["on"]:
        word = groups["ow"]
        ordinal_ending = re.fullmatch(r"(?:i?n)?chi((?:si)?(?:ning|ni|ga|da|dan|lar)?)", word, re.I)

        if ordinal_ending:
            return [ordinal(words) + ordinal_ending.group(1) for words in numbers(groups["on"])]

        found = []
        for words in numbers(groups["on"]):
            found.append(f"{ordinal(words)} {word}")
            found.append(f"{words} {word}")
            found.append(attach(words, word))
        return found

    # A decimal: 2,5.
    if groups["dd"]:
        return decimals(groups["dn"], groups["ds"], groups["dd"])

    # A number with a suffix: 5ta -> "beshta", "beshinchi ta", "besh ta".
    if groups["gw"]:
        found = []
        for words in numbers(groups["gn"]):
            found.append(attach(words, groups["gw"]))
            found.append(f"{ordinal(words)} {groups['gw']}")
            found.append(f"{words} {groups['gw']}")
        return found

    # A plain number.
    if groups["n"]:
        return numbers(groups["n"])

    # A symbol.
    return SYM[groups["sym"]]


def render(text, matches, candidates, picked):
    """
    The text with every number / symbol (matches) replaced by its picked reading (candidates[i][picked[i]]).
    A reading at the start of a sentence gets a capital letter.
    """
    pieces = []
    position = 0

    for match, readings_of_it, choice in zip(matches, candidates, picked):
        reading = readings_of_it[choice]

        text_before = text[:match.start()].rstrip()
        starts_sentence = not text_before or text_before[-1] in ".!?…"
        if starts_sentence:
            reading = reading[:1].upper() + reading[1:]

        pieces.append(text[position:match.start()])
        pieces.append(reading)
        position = match.end()

    pieces.append(text[position:])

    # One space between words.
    return re.sub(r"\s+", " ", "".join(pieces)).strip()
