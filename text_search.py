import csv
import math
import os
import re
from collections import Counter, defaultdict

DATA = "assignment2_data"
WHISPER = os.path.join(DATA, "whisper")
METADATA = os.path.join(DATA, "videos_metadata.csv")
PAD_MS = 1000
META_WEIGHT = 0.3
K1, B = 1.2, 0.75

STOP = set("""a an and are as at be but by for from has have he her his i if in into is it its
me my no not of on or our she so that the their them then there they this to was we were what
when which who will with you your yeah oh ooh uh um music thank thanks""".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP and len(w) > 1]


def to_ms(stamp):
    parts = stamp.replace(",", ".").split(":")
    seconds = float(parts[-1])
    minutes = int(parts[-2]) if len(parts) >= 2 else 0
    hours = int(parts[-3]) if len(parts) >= 3 else 0
    # ms = ((h × 60 + m) × 60 + s) × 1000
    return round(((hours * 60 + minutes) * 60 + seconds) * 1000)


CUE = re.compile(r"([\d:.,]+)\s*-->\s*([\d:.,]+)[^\n]*\n(.*?)(?:\n\s*\n|\Z)", re.S)


def read_vtt(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        content = f.read().replace("\r\n", "\n")
    return [(to_ms(a), to_ms(b), " ".join(t.split())) for a, b, t in CUE.findall(content)]


class BM25:
    def __init__(self, docs):
        self.n = len(docs)
        self.lengths = [len(d) for d in docs]
        self.avg = (sum(self.lengths) / self.n) if self.n else 1
        self.postings = defaultdict(list)
        for i, d in enumerate(docs):
            for w, c in Counter(d).items():
                self.postings[w].append((i, c))

    def scores(self, query_words):
        result = defaultdict(float)
        for w in set(query_words):
            plist = self.postings.get(w, [])
            if not plist:
                continue
            # BM25 idf(t) = ln(1 + (N − n(t) + 0.5) / (n(t) + 0.5))
            idf = math.log(1 + (self.n - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, tf in plist:
                # BM25(d, q) = Σ_t idf(t) · tf·(k1 + 1) / (tf + k1·(1 − b + b·|d| / avgdl)),  k1 = 1.2, b = 0.75
                norm = K1 * (1 - B + B * self.lengths[i] / self.avg)
                result[i] += idf * tf * (K1 + 1) / (tf + norm)
        return result


class TextIndex:
    def __init__(self, shots):
        self.keys = list(shots)
        by_video = defaultdict(list)
        for key in self.keys:
            by_video[key[0]].append(key)

        vtt_files = {}
        for folder, _, files in os.walk(WHISPER):
            for name in files:
                if name.endswith(".vtt"):
                    vtt_files[name[:-4]] = os.path.join(folder, name)

        self.speech = {}
        for v, keys in by_video.items():
            cues = read_vtt(vtt_files[v]) if v in vtt_files else []
            for key in keys:
                start, end = shots[key]
                said = [t for a, b, t in cues if a < end + PAD_MS and b > start - PAD_MS]
                self.speech[key] = " ".join(said)
        self.shot_bm25 = BM25([tokens(self.speech[k]) for k in self.keys])

        self.videos, meta_docs = [], []
        if os.path.exists(METADATA):
            with open(METADATA, encoding="utf-8", errors="ignore") as f:
                for row in csv.DictReader(f):
                    lower = {k.lower(): (v or "") for k, v in row.items() if k}
                    vid = lower.get("v3cid") or lower.get("v3c_id") or lower.get("id")
                    if vid and vid.zfill(5) in by_video:
                        text = " ".join(lower.get(c, "") for c in ("title", "description", "tags", "categories"))
                        self.videos.append(vid.zfill(5))
                        meta_docs.append(tokens(text))
        self.meta_bm25 = BM25(meta_docs) if meta_docs else None
        self.by_video = by_video
        print(f"Text index: {len(vtt_files)} transcripts found, {len(self.videos)} videos with metadata")

    def search(self, query, k=1000):
        words = tokens(query)
        total = defaultdict(float)
        for i, s in self.shot_bm25.scores(words).items():
            total[self.keys[i]] += s
        if self.meta_bm25:
            for i, s in self.meta_bm25.scores(words).items():
                for key in self.by_video[self.videos[i]]:
                    # score(shot) = BM25_speech(shot) + 0.3 × BM25_metadata(video)
                    total[key] += META_WEIGHT * s
        best = sorted(total.items(), key=lambda x: -x[1])[:k]
        return best
