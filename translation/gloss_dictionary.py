"""Gloss dictionary and gloss-to-text translation.

Two levels, reported honestly:
  * Word level  : GLOSS -> English / Hindi / Telugu / Tamil / Kannada word (dictionary lookup).
  * Sentence    : gloss sequence -> English sentence with a small rule-based grammar layer
                  (ISL tends to put the verb last and question words at the end, English does not).
                  This is a transparent baseline, NOT full sign-language translation. For real
                  sentence translation plug in a trained seq2seq model (translation/seq2seq.py).

Translations in data/metadata/glosses.csv should be checked by native speakers before use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ml import config

LANGUAGES = {"en": "english", "hi": "hindi", "te": "telugu", "ta": "tamil", "kn": "kannada"}
WH_ORDER = ("wh",)
POSSESSIVE = {"I": "my", "YOU": "your", "HE": "his", "SHE": "her", "IT": "its", "WE": "our", "THEY": "their",
              "YOU_PLURAL": "your"}
MOTION_VERBS = {"GO"}


@dataclass
class GlossEntry:
    gloss: str
    words: dict
    pos: str = "noun"
    category: str = ""
    related: list[str] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> dict:
        return {"gloss": self.gloss, "translations": self.words, "pos": self.pos, "category": self.category,
                "related": self.related, "description": self.description}


class GlossDictionary:
    def __init__(self, csv_path: str | Path | None = None):
        path = Path(csv_path or config.METADATA_DIR / "glosses.csv")
        df = pd.read_csv(path, dtype=str).fillna("")
        self.entries: dict[str, GlossEntry] = {}
        for row in df.to_dict("records"):
            g = row["gloss"].strip().upper()
            self.entries[g] = GlossEntry(
                gloss=g,
                words={code: row.get(col, "") for code, col in LANGUAGES.items()},
                pos=row.get("pos", "noun") or "noun",
                category=row.get("category", ""),
                related=[r.strip() for r in row.get("related", "").split(";") if r.strip()],
                description=row.get("description", ""),
            )
        if csv_path is None:  # the default vocabulary also includes words added by users
            from ml import custom_signs
            for row in custom_signs.load():
                g = row["gloss"].upper()
                words = {code: row.get(col, "") for code, col in LANGUAGES.items()}
                if g in self.entries:  # an existing gloss: only fill translations it is missing
                    e = self.entries[g]
                    e.words = {c: e.words.get(c) or words.get(c, "") for c in LANGUAGES}
                    continue
                self.entries[g] = GlossEntry(gloss=g, words=words, pos=row.get("pos") or "noun",
                                             category="custom", description=row.get("description", ""))

    def __contains__(self, gloss: str) -> bool:
        return gloss.upper() in self.entries

    def get(self, gloss: str) -> GlossEntry | None:
        return self.entries.get(gloss.upper())

    def word(self, gloss: str, lang: str = "en") -> str:
        """Dictionary word; unknown glosses fall back to the gloss in lower case (and are flagged)."""
        if lang not in LANGUAGES:
            raise ValueError(f"Unsupported language '{lang}'. Use one of {list(LANGUAGES)}")
        e = self.get(gloss)
        if e and e.words.get(lang):
            return e.words[lang]
        return gloss.replace("_", " ").lower()

    def translate_gloss(self, gloss: str) -> dict:
        e = self.get(gloss)
        return {"gloss": gloss.upper(), "known": e is not None,
                "translations": {code: self.word(gloss, code) for code in LANGUAGES}}

    # ------------------------------------------------------------ sentence level
    def to_english(self, glosses: list[str]) -> str:
        """Rule-based gloss-to-English (see english_from_tagged for the rules)."""
        toks = [g.upper() for g in glosses if g and g.strip()]
        return english_from_tagged([(g, self.get(g).pos if self.get(g) else _guess_pos(self.word(g)), self.word(g))
                                    for g in toks])

    def translate_sequence(self, glosses: list[str], target_language: str = "en") -> dict:
        unknown = [g for g in glosses if g.upper() not in self.entries]
        if target_language == "en":
            text, method = self.to_english(glosses), "rule-based gloss-to-English (baseline)"
        else:
            text = " ".join(self.word(g, target_language) for g in glosses)
            method = "word-by-word dictionary translation (not a grammatical sentence)"
        return {"glosses": [g.upper() for g in glosses], "target_language": target_language,
                "translation": text, "method": method, "unknown_glosses": unknown}


# Glosses missing from the dictionary are tagged by guess: a common verb is placed as the verb (YESTERDAY I
# DOCTOR SEE -> "Yesterday, I saw the doctor."), anything else as a noun. They stay flagged as unknown.
COMMON_VERBS = {
    "go", "come", "eat", "drink", "see", "look", "watch", "want", "need", "like", "love", "know", "think", "say",
    "tell", "ask", "give", "take", "make", "do", "get", "buy", "sell", "pay", "read", "write", "learn", "teach",
    "study", "work", "play", "help", "call", "meet", "live", "stay", "sleep", "wake", "walk", "run", "sit", "stand",
    "open", "close", "start", "begin", "stop", "finish", "wait", "bring", "send", "use", "find", "lose", "win",
    "keep", "leave", "feel", "hear", "speak", "talk", "understand", "remember", "forget", "try", "become", "cook",
    "wash", "clean", "drive", "travel", "visit", "build", "carry", "show", "spend", "sing", "dance", "cry", "laugh",
    "smile", "die", "save", "change", "move", "put", "cut", "draw", "paint", "sign", "answer", "explain", "believe",
    "hope", "agree", "decide", "plan", "prepare", "order", "share", "enjoy", "choose", "follow", "fly", "swim",
    "climb", "jump", "fall", "throw", "catch", "listen", "care", "worry", "miss", "receive", "return", "have",
}


def _guess_pos(word: str) -> str:
    return "verb" if word in COMMON_VERBS else "noun"


# ----------------------------------------------------------------------------- grammar rules
# ISL commonly orders a sentence Time - Subject - Object - Verb, puts question words and negation
# at the end and places adjectives after the noun. English needs Subject - Verb - Object, verb
# agreement, articles and a question word first. These rules cover those patterns; anything
# outside them still produces readable output, and the method is always labelled as a baseline.
UNCOUNTABLE = {"water", "food", "education", "money", "peace", "technology", "energy", "science", "religion",
               "death", "war", "medicine", "transportation", "clothing", "paint", "paper", "soap", "time", "police",
               "India", "God"}
PLURAL_SUBJECTS = {"YOU", "WE", "THEY", "YOU_PLURAL"}
OBJECT_FORMS = {"I": "me", "YOU": "you", "HE": "him", "SHE": "her", "IT": "it", "WE": "us", "THEY": "them",
                "YOU_PLURAL": "you"}
PAST_TIMES = {"YESTERDAY"}
WEEKDAYS = {"SUNDAY", "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY"}
IRREGULAR_PAST = {
    "go": "went", "eat": "ate", "read": "read", "write": "wrote", "do": "did", "see": "saw", "come": "came",
    "drink": "drank", "give": "gave", "take": "took", "make": "made", "get": "got", "buy": "bought", "sell": "sold",
    "pay": "paid", "teach": "taught", "think": "thought", "know": "knew", "say": "said", "tell": "told", "meet": "met",
    "sleep": "slept", "wake": "woke", "run": "ran", "sit": "sat", "stand": "stood", "begin": "began", "bring": "brought",
    "send": "sent", "find": "found", "lose": "lost", "win": "won", "keep": "kept", "leave": "left", "feel": "felt",
    "hear": "heard", "speak": "spoke", "understand": "understood", "forget": "forgot", "become": "became",
    "drive": "drove", "build": "built", "spend": "spent", "sing": "sang", "put": "put", "cut": "cut", "draw": "drew",
    "fly": "flew", "swim": "swam", "fall": "fell", "throw": "threw", "catch": "caught", "have": "had",
    "choose": "chose", "show": "showed", "learn": "learned", "die": "died", "cry": "cried", "try": "tried",
}
QUESTION_GREETINGS = {"HOW_ARE_YOU", "WHAT_ARE_YOU_DOING"}
KINSHIP = {"MOTHER", "FATHER", "GRANDFATHER", "GRANDMOTHER"}   # used like names: "Mother wants water."
ANIMATE = KINSHIP | {  # people and animals can be the subject even without a pronoun
    "TEACHER", "STUDENT", "DOCTOR", "FRIEND", "DOG", "CAT", "FISH", "BIRD", "COW", "MOUSE", "HORSE", "ANIMAL",
    "SON", "DAUGHTER", "PARENT", "BABY", "MAN", "WOMAN", "BROTHER", "SISTER", "FAMILY", "HUSBAND", "WIFE", "KING",
    "QUEEN", "PRESIDENT", "NEIGHBOUR", "BOY", "GIRL", "CHILD", "ADULT", "PLAYER", "CROWD", "LAWYER", "PATIENT",
    "WAITER", "SECRETARY", "PRIEST", "POLICE", "SOLDIER", "ARTIST", "AUTHOR", "MANAGER", "REPORTER", "ACTOR", "TEAM"}
BARE_PLACES = {"SCHOOL": "to school", "HOUSE": "home"}  # "go to school", "go home"
FUTURE_TIMES = {"TOMORROW"}


def _past(verb: str) -> str:
    if verb in IRREGULAR_PAST:
        return IRREGULAR_PAST[verb]
    return verb + ("d" if verb.endswith("e") else "ed")


def _third_person(verb: str) -> str:
    if verb in ("go", "do"):
        return verb + "es"
    if verb.endswith(("s", "sh", "ch", "x")):
        return verb + "es"
    return verb + "s"


def _np(g: str, w: str, role: str) -> list[str]:
    """Noun phrase for a subject or an object."""
    if g in KINSHIP:
        return ["my", w] if role == "object" else [w]
    if w in UNCOUNTABLE:
        return [w]
    if role == "subject":
        return ["the", w]
    return [_article(w), w]


def english_from_tagged(tagged: list[tuple[str, str, str]]) -> str:
    """tagged = [(GLOSS, part_of_speech, english_word), ...] in ISL order -> one English sentence."""
    if not tagged:
        return ""
    greet = [w for g, p, w in tagged if p == "greeting"]
    yes = any(g == "YES" for g, p, w in tagged)
    neg = any(g == "NO" for g, p, w in tagged)
    content = [(g, p, w) for g, p, w in tagged if p not in ("greeting", "particle")]
    prefix = [w for w in greet] + (["yes"] if yes else [])
    if not content:
        if neg and not prefix:
            return "No."
        end = "?" if any(g in QUESTION_GREETINGS for g, p, w in tagged if p == "greeting") and \
            tagged[-1][0] in QUESTION_GREETINGS else "."
        return _sentence([", ".join(prefix)], end)

    if len(content) == 1 and content[0][1] == "adj":  # a lone adjective sign (e.g. thumbs-up GOOD) -> "Good."
        return _sentence([", ".join(prefix + [content[0][2]])], ".")

    times = [(g, w) for g, p, w in content if p == "time"]
    wh = [(g, w) for g, p, w in content if p == "wh"]
    verbs = [(g, w) for g, p, w in content if p == "verb"]
    core = [(g, p, w) for g, p, w in content if p not in ("time", "wh", "verb")]
    future = any(g in FUTURE_TIMES for g, _ in times)
    past = any(g in PAST_TIMES for g, _ in times)
    time_words = [x for g, tw in times for x in (["on", _cap(tw)] if g in WEEKDAYS else [tw])]

    # adjectives that follow a noun modify it (ISL: BOOK RED = "red book")
    nps: list[dict] = []
    pending_adj: list[str] = []
    for g, p, w in core:
        if p == "adj":
            if nps and nps[-1]["kind"] == "noun" and not nps[-1]["adj"]:
                nps[-1]["adj"].append(w)
            else:
                pending_adj.append(w)
        else:
            nps.append({"g": g, "w": w, "kind": "pronoun" if p == "pronoun" else "noun", "adj": []})

    # without a verb, adjectives are the predicate: DOG GOOD -> "The dog is good."
    if not verbs and not wh:
        for n in nps:
            pending_adj += n["adj"]
            n["adj"] = []

    # subject: a pronoun, else an animate noun (person / animal), else for "X is ADJ" any noun
    subj = next((n for n in nps if n["kind"] == "pronoun"), None)
    if subj is None and (verbs or wh) and nps and nps[0]["g"] in ANIMATE:
        subj = nps[0]
    if subj is None and not verbs and pending_adj and nps:
        subj = nps[0]
    objects = [n for n in nps if n is not subj]
    # possession: a person or animal followed by a thing (I FRIEND HOUSE GO -> "my friend's house")
    merged: list[dict] = []
    for n in objects:
        if merged and merged[-1]["g"] in ANIMATE and n["kind"] == "noun" and n["g"] not in ANIMATE and not merged[-1].get("of"):
            n = dict(n, of=merged.pop())
        merged.append(n)
    objects = merged

    def subj_words() -> list[str]:
        if subj is None:
            return []
        if subj["kind"] == "pronoun":
            return [subj["w"]]
        return _np(subj["g"], subj["w"], "subject")  # noqa: B023

    def obj_words(n: dict, action: str | None) -> list[str]:
        if n["kind"] == "pronoun":
            return [OBJECT_FORMS.get(n["g"], n["w"])]
        if n.get("of"):
            owner = n["of"]
            return (["to"] if action == "GO" else []) + ["my" if owner["g"] in KINSHIP | {"FRIEND"} else "the", owner["w"] + "'s"] + n["adj"] + [n["w"]]
        if action == "GO":
            if n["g"] in BARE_PLACES:
                return BARE_PLACES[n["g"]].split()
            return ["to", "the", n["w"]]
        head = n["adj"] + [n["w"]]
        if n["g"] in KINSHIP:
            return ["my"] + head
        if n["w"] in UNCOUNTABLE:
            return head
        return [_article(head[0])] + head

    third = subj is not None and subj["g"] != "I" and subj["g"] not in PLURAL_SUBJECTS
    if past:
        be = "were" if subj and subj["g"] in PLURAL_SUBJECTS else "was"
    else:
        be = "am" if subj and subj["g"] == "I" else "are" if subj and subj["g"] in PLURAL_SUBJECTS else "is"

    # ---------------------------------------------------------------- questions
    if wh:
        q = wh[0][1]
        if not verbs:
            if subj is not None and subj["kind"] == "pronoun" and objects:      # YOU NAME WHAT
                words = [q, "is", POSSESSIVE.get(subj["g"], subj["w"])] + [objects[0]["w"]]
            elif subj is not None and subj["kind"] == "pronoun":                 # YOU WHERE
                words = [q, be, subj["w"]]
            elif nps:                                                           # HOSPITAL WHERE
                n = nps[0]
                words = [q, "is"] + ([n["w"]] if n["g"] in KINSHIP else ["the"] + n["adj"] + [n["w"]])
            else:
                words = [q]
            words += pending_adj
        else:
            aux = "will" if future else "did" if past else ("does" if third else "do")
            main = verbs[-1]
            objs = [w for n in objects for w in obj_words(n, None)] if q != "where" else []
            words = [q, aux] + (subj_words() or ["you"]) + [main[1]] + objs
        if times:
            words += time_words
        return _sentence(([", ".join(prefix) + ","] if prefix else []) + words, "?")

    # ---------------------------------------------------------------- statements
    words: list[str] = []
    if prefix:
        words.append(", ".join(prefix) + ",")
    if times:
        words += time_words
        words[-1] += ","
    if verbs:
        names = [g for g, _ in verbs]
        if "WANT" in names and len(verbs) > 1:          # I SCHOOL GO WANT -> I want to go to school
            main, extra = ("WANT", "want"), [v for v in verbs if v[0] != "WANT"]
        else:
            main, extra = verbs[-1], verbs[:-1]
        action = (extra[-1][0] if extra else main[0])
        if future:
            vp = ["will", "not", main[1]] if neg else ["will", main[1]]
        elif past:
            vp = ["did", "not", main[1]] if neg else [_past(main[1])]
        elif neg:
            vp = ["does" if third else "do", "not", main[1]]
        else:
            vp = [_third_person(main[1]) if third else main[1]]
        if extra:
            vp += ["to"] + [w for _, w in extra]
        objs: list[str] = []
        for i, n in enumerate(objects):
            if i:
                objs.append("and")
            objs += obj_words(n, action)
        words += subj_words() + vp + objs + pending_adj
    elif pending_adj:                                  # DOG GOOD -> The dog is good.
        words += subj_words() + [(f"{be} not" if neg else be) if subj else "is"] + pending_adj
    elif len(nps) >= 2 and nps[0]["kind"] == "pronoun" and nps[1]["kind"] == "noun":  # SHE TEACHER -> She is a teacher.
        words += [nps[0]["w"], f"{be} not" if neg else be] + obj_words(nps[1], None)
    else:                                              # only nouns / pronouns
        for i, n in enumerate(nps):
            if i:
                words.append("and")
            words += n["adj"] + [n["w"]]
        if neg:
            words.append("no")
    return _sentence(words, ".")


def _cap(word: str) -> str:
    return word[:1].upper() + word[1:]


def _article(word: str) -> str:
    if word in UNCOUNTABLE:  # uncountable and proper nouns take no article
        return ""
    return "an" if word[:1].lower() in "aeiou" else "a"


def _sentence(words: list[str], end: str) -> str:
    words = [w for w in words if w]
    if not words:
        return ""
    s = " ".join(words)
    return s[0].upper() + s[1:] + end
