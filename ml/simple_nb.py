import re, json, math
from collections import defaultdict, Counter

SPANISH_STOPWORDS = {
    "el","la","los","las","un","una","unos","unas","de","del","al","a","y","o","u","que","en","con",
    "por","para","se","su","sus","un","una","es","son","ser","como","ya","no","sí","si","lo","le","les",
    "este","esta","estos","estas","hay","más","menos","mi","mis","tu","tus"
}

TOKEN_RE = re.compile(r"[a-záéíóúüñ]+")

def tokenize(text:str):
    text = (text or "").lower()
    words = TOKEN_RE.findall(text)
    return [w for w in words if w not in SPANISH_STOPWORDS and len(w) > 2]

def train_naive_bayes(samples):
    """
    samples: lista de (texto:str, etiqueta:str)
    retorna un dict 'modelo' serializable a JSON.
    """
    class_docs = defaultdict(list)
    for txt, y in samples:
        class_docs[y].append(tokenize(txt))

    vocab = set()
    class_word_counts = {}
    class_totals = {}
    class_priors = {}

    total_docs = sum(len(docs) for docs in class_docs.values())
    for cls, docs in class_docs.items():
        wc = Counter()
        for tokens in docs:
            wc.update(tokens)
            vocab.update(tokens)
        class_word_counts[cls] = dict(wc)
        class_totals[cls] = sum(wc.values())
        class_priors[cls] = len(docs) / total_docs if total_docs else 1.0

    model = {
        "vocab_size": len(vocab),
        "class_word_counts": class_word_counts,
        "class_totals": class_totals,
        "class_priors": class_priors,
        "alpha": 1.0
    }
    return model

def predict_proba(model, text):
    alpha = model["alpha"]
    V = model["vocab_size"] or 1
    priors = model["class_priors"]
    word_counts = model["class_word_counts"]
    totals = model["class_totals"]

    tokens = tokenize(text)
    logpost = {}
    for cls in priors.keys():
        logp = math.log(priors.get(cls, 1e-9))
        total_cls = totals.get(cls, 0)
        wc = word_counts.get(cls, {})
        for w in tokens:
            count_w = wc.get(w, 0)
            logp += math.log((count_w + alpha) / (total_cls + alpha * V))
        logpost[cls] = logp

    # normaliza tipo softmax para probs
    maxlog = max(logpost.values()) if logpost else 0.0
    exps = {c: math.exp(v - maxlog) for c, v in logpost.items()}
    Z = sum(exps.values()) or 1.0
    probs = {c: exps[c] / Z for c in exps}
    # clase ganadora
    best = max(probs, key=probs.get) if probs else None
    return best, probs

def save_model(model, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f)

def load_model(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
