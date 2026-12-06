#!/usr/bin/env python3
"""Prepare train/test text splits from ZhuangBench (MIT). Seed fixed for reproducibility."""
import json, re, random, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / 'data/zhuangbench/data/parallel_corpus.json'
OUT = ROOT / 'data/splits'
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261206
N_TRAIN = 400
N_TEST = 80
MIN_CHARS = 8
MAX_CHARS = 80  # keep TTS/CPU manageable

def normalize_za(s: str) -> str:
    s = s.strip()
    # unify punctuation / fullwidth colon etc.
    s = s.replace('：', ':').replace('，', ',').replace('。', '.').replace('；', ';')
    s = s.replace('（', '(').replace('）', ')').replace('"', '"').replace('"', '"')
    s = re.sub(r'\s+', ' ', s)
    return s

def is_latin_zhuang(s: str) -> bool:
    # mostly Latin letters/digits/punct; allow common tone letters already in a-z
    if not s:
        return False
    letters = sum(ch.isalpha() for ch in s)
    non_ascii_cjk = sum(1 for ch in s if '\u4e00' <= ch <= '\u9fff')
    if non_ascii_cjk > 0:
        return False
    if letters < 5:
        return False
    # reject too many odd symbols
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?-'()/%")
    bad = sum(1 for ch in s if ch not in allowed)
    return bad / max(len(s), 1) < 0.05

def main():
    rows = json.loads(SRC.read_text(encoding='utf-8'))
    cands = []
    for i, r in enumerate(rows):
        za = normalize_za(r.get('za', ''))
        if MIN_CHARS <= len(za) <= MAX_CHARS and is_latin_zhuang(za):
            cands.append({
                'id': f'zb_{i:05d}',
                'za': za,
                'zh': r.get('zh', ''),
                'source': r.get('source', ''),
            })
    # unique by text
    seen = set()
    uniq = []
    for c in cands:
        key = c['za'].lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    rng = random.Random(SEED)
    rng.shuffle(uniq)
    need = N_TRAIN + N_TEST
    if len(uniq) < need:
        raise SystemExit(f'Not enough candidates: {len(uniq)} < {need}')
    selected = uniq[:need]
    test = selected[:N_TEST]
    train = selected[N_TEST:N_TEST + N_TRAIN]
    meta = {
        'seed': SEED,
        'n_train': len(train),
        'n_test': len(test),
        'min_chars': MIN_CHARS,
        'max_chars': MAX_CHARS,
        'source': 'luciusssss/ZhuangBench parallel_corpus.json (MIT)',
        'note': 'Texts are Standard Zhuang Latin (za). TTS/ASR adapters are Yongbei Zhuang (zyb); orthography is related but not identical.',
    }
    (OUT / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'train.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in train) + '\n', encoding='utf-8')
    (OUT / 'test.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in test) + '\n', encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print('examples train0:', train[0]['za'])
    print('examples test0:', test[0]['za'])

if __name__ == '__main__':
    main()
