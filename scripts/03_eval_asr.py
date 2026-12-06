#!/usr/bin/env python3
"""Evaluate MMS ASR (zyb adapter) or a fine-tuned adapter checkpoint on a manifest. Metric: CER + WER on lowercased Latin."""
import argparse, json, pathlib, re, time, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from textnorm import norm_text
import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, AutoProcessor
from jiwer import cer, wer, process_characters, process_words

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_jsonl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='facebook/mms-1b-all')
    ap.add_argument('--adapter', default='zyb')
    ap.add_argument('--adapter_path', default='')  # optional local adapter dir/file
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='baseline')
    args = ap.parse_args()

    device = torch.device('cpu')
    cache = str(ROOT / 'models/hf')
    print('Loading model...', flush=True)
    processor = AutoProcessor.from_pretrained(args.model, cache_dir=cache)
    model = Wav2Vec2ForCTC.from_pretrained(args.model, cache_dir=cache)
    # always start from zyb adapter vocab
    model.load_adapter(args.adapter)
    processor.tokenizer.set_target_lang(args.adapter)
    if args.adapter_path:
        p = pathlib.Path(args.adapter_path)
        if p.is_file() and p.suffix == '.pt':
            state = torch.load(p, map_location='cpu')
            missing, unexpected = model.load_state_dict(state, strict=False)
            print('loaded', p, 'missing', len(missing), 'unexpected', len(unexpected), flush=True)
        elif (p / 'adapter_final.pt').exists():
            state = torch.load(p / 'adapter_final.pt', map_location='cpu')
            missing, unexpected = model.load_state_dict(state, strict=False)
            print('loaded adapter_final.pt missing', len(missing), 'unexpected', len(unexpected), flush=True)
        else:
            print('WARNING: adapter_path not usable, using stock adapter', flush=True)
    model = model.to(device).eval()

    rows = load_jsonl(args.manifest)
    if args.limit:
        rows = rows[:args.limit]

    refs, hyps, details = [], [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        wav_path = ROOT / r['audio']
        audio, sr = sf.read(str(wav_path), dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000
        inputs = processor(audio, sampling_rate=sr, return_tensors='pt', padding=True)
        with torch.no_grad():
            logits = model(inputs.input_values.to(device)).logits
        pred_ids = torch.argmax(logits, dim=-1)[0]
        hyp = processor.decode(pred_ids)
        ref = norm_text(r['za'])
        hyp_n = norm_text(hyp)
        refs.append(ref)
        hyps.append(hyp_n)
        details.append({
            'id': r['id'],
            'ref': ref,
            'hyp': hyp_n,
            'zh': r.get('zh', ''),
            'duration_sec': r.get('duration_sec'),
        })
        if (i + 1) % 10 == 0 or i == 0:
            print(f'[{args.tag}] {i+1}/{len(rows)} elapsed={time.time()-t0:.1f}s', flush=True)
            print(' REF:', ref[:100], flush=True)
            print(' HYP:', hyp_n[:100], flush=True)

    # CER/WER; empty hyp edge case
    cer_v = float(cer(refs, hyps))
    wer_v = float(wer(refs, hyps))
    # also char-level accuracy-ish
    out = {
        'tag': args.tag,
        'model': args.model,
        'adapter': args.adapter,
        'adapter_path': args.adapter_path,
        'n': len(rows),
        'CER': cer_v,
        'WER': wer_v,
        'CER_pct': round(100 * cer_v, 2),
        'WER_pct': round(100 * wer_v, 2),
        'error_rate_primary': 'CER',
        'normalization': 'lower + unify some punct + collapse whitespace',
        'notes': 'Primary metric CER on Latin Zhuang orthography (character error rate). WER is space-tokenized word error rate.',
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({'summary': out, 'details': details}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
