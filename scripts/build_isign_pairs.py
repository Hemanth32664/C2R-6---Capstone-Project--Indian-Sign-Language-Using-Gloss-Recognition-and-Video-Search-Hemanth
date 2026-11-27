"""Build gloss -> English training pairs from iSign sentences (data/external/isign/iSign_v1.1.csv).

iSign gives English sentences for ISL videos but no glosses, so each sentence is turned into a *pseudo-gloss*
with the rules ISL linguistics describes and our translator assumes: no articles, copulas or auxiliaries;
words in base form and upper case; time words first; question words and negation at the end; the main verb
after its object (SOV). This is the standard workaround when gloss annotations are missing; say so in the report.

Split by source video (uid = <video_id>-<n>), so sentences from one video never appear in two splits.

    python scripts/build_isign_pairs.py --max-train 20000
    -> data/metadata/isign_pairs.csv  (gloss_sequence, english_text, split, uid)
"""
from __future__ import annotations

import argparse
import re
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from ml import config  # noqa: E402

DROP = {"a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being", "do", "does", "did", "to", "of",
        "will", "shall", "would", "should", "can", "could", "may", "might", "must", "has", "have", "had", "very",
        "so", "just", "that", "which", "this", "these", "those", "there", "it's", "its"}
TIME = {"today", "tomorrow", "yesterday", "now", "later", "morning", "evening", "night", "afternoon", "monday",
        "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "week", "month", "year", "always"}
WH = {"what", "where", "when", "who", "why", "how", "which", "whom", "whose"}
NEG = {"not", "no", "never", "n't", "don't", "doesn't", "didn't", "won't", "can't", "cannot", "isn't", "aren't",
       "wasn't", "weren't"}
IRREGULAR = {"went": "go", "gone": "go", "goes": "go", "ate": "eat", "eaten": "eat", "saw": "see", "seen": "see",
             "came": "come", "took": "take", "taken": "take", "gave": "give", "given": "give", "made": "make",
             "said": "say", "told": "tell", "thought": "think", "bought": "buy", "brought": "bring", "felt": "feel",
             "found": "find", "got": "get", "knew": "know", "known": "know", "left": "leave", "met": "meet",
             "paid": "pay", "ran": "run", "sat": "sit", "slept": "sleep", "spoke": "speak", "stood": "stand",
             "taught": "teach", "wrote": "write", "written": "write", "drank": "drink", "began": "begin",
             "became": "become", "kept": "keep", "lost": "lose", "sent": "send", "spent": "spend", "won": "win",
             "has": "have", "had": "have", "children": "child", "men": "man", "women": "woman", "people": "person",
             "i'm": "i", "i've": "i", "you're": "you", "we're": "we", "they're": "they", "he's": "he", "she's": "she"}
VERBS = {"go", "come", "eat", "drink", "see", "look", "watch", "want", "need", "like", "love", "know", "think", "say",
         "tell", "ask", "give", "take", "make", "do", "get", "buy", "sell", "pay", "read", "write", "learn", "teach",
         "study", "work", "play", "help", "call", "meet", "live", "stay", "sleep", "wake", "walk", "run", "sit",
         "stand", "open", "close", "start", "begin", "stop", "finish", "wait", "bring", "send", "use", "find",
         "lose", "win", "keep", "leave", "feel", "hear", "speak", "talk", "understand", "remember", "forget", "try",
         "become", "cook", "wash", "clean", "drive", "travel", "visit", "build", "carry", "show", "spend", "sing",
         "dance", "cry", "laugh", "smile", "die", "kill", "save", "change", "move", "put", "cut", "draw", "paint",
         "sign", "answer", "explain", "believe", "hope", "agree", "decide", "plan", "prepare", "order", "share",
         "enjoy", "choose", "follow", "protect", "allow", "fly", "swim", "climb", "jump", "fall", "throw", "catch",
         "hit", "fight", "marry", "grow", "plant", "rain", "listen", "care", "worry", "miss", "receive", "return"}


POSSESSIVE = {"my": "i", "me": "i", "your": "you", "his": "he", "him": "he", "her": "she", "our": "we", "us": "we",
              "their": "they", "them": "they"}  # ISL points to the person; glosses use the pronoun


def base(word: str) -> str:
    w = IRREGULAR.get(word, word)
    w = POSSESSIVE.get(w, w)
    if w in VERBS:
        return w
    for suf, rep in (("ying", "y"), ("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            stem = w[: len(w) - len(suf)] + rep
            for cand in (stem, stem + "e", stem[:-1] if len(stem) > 3 and stem[-1] == stem[-2] else stem):
                if cand in VERBS:
                    return cand
            if suf in ("s", "es") and not w.endswith(("ss", "us", "is")):
                return stem  # plural noun -> singular gloss
    return w


def pseudo_gloss(sentence: str) -> str:
    words = re.findall(r"[a-zA-Z']+", sentence.lower())
    times, whs, neg, verbs, rest = [], [], False, [], []
    for w in words:
        if w in NEG or w.endswith("n't"):
            neg = True
            continue
        w = w.strip("'")
        if not w or w in DROP:
            continue
        b = base(w)
        if not b or b in DROP:
            continue
        if b in TIME:
            times.append(b)
        elif b in WH:
            whs.append(b)
        elif b in VERBS:
            verbs.append(b)
        else:
            rest.append(b)
    seq = times + rest + verbs + whs + (["no"] if neg else [])
    seq = [g for i, g in enumerate(seq) if i == 0 or g != seq[i - 1]]  # "I gave my book" -> I BOOK GIVE
    return " ".join(g.upper() for g in seq)


def split_of(video_id: str) -> str:
    h = zlib.crc32(video_id.encode()) % 100
    return "test" if h < 5 else "val" if h < 10 else "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.DATA_DIR / "external" / "isign" / "iSign_v1.1.csv"))
    ap.add_argument("--out", default=str(config.METADATA_DIR / "isign_pairs.csv"))
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=12)
    ap.add_argument("--max-train", type=int, default=20000, help="cap the training pairs (CPU training time)")
    ap.add_argument("--max-eval", type=int, default=600, help="cap val and test pairs each")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype=str).dropna(subset=["uid", "text"])
    df["text"] = df["text"].str.strip()
    n_words = df["text"].str.split().str.len()
    letters = df["text"].str.count(r"[A-Za-z]") / df["text"].str.len().clip(lower=1)
    df = df[(n_words >= args.min_words) & (n_words <= args.max_words) & (letters > 0.6)]
    df = df[~df["text"].str.match(r"(?i)^(page|chapter|lesson|part)\s+\d+")]
    df["video_id"] = df["uid"].str.rsplit("-", n=1).str[0]
    df["split"] = df["video_id"].map(split_of)
    df["gloss_sequence"] = df["text"].map(pseudo_gloss)
    df = df[df["gloss_sequence"].str.split().str.len() >= 2].drop_duplicates(subset=["gloss_sequence", "text"])
    parts = []
    for s, cap in (("train", args.max_train), ("val", args.max_eval), ("test", args.max_eval)):
        d = df[df["split"] == s]
        parts.append(d.sample(n=min(cap, len(d)), random_state=config.SEED))
    out = pd.concat(parts).rename(columns={"text": "english_text"})[["gloss_sequence", "english_text", "split", "uid"]]
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: " + ", ".join(f"{k} {v}" for k, v in out["split"].value_counts().items()))
    for _, r in out.head(8).iterrows():
        print(f"  {r['gloss_sequence']:45s} -> {r['english_text']}")


if __name__ == "__main__":
    main()
