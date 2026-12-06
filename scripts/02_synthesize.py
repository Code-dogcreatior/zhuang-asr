#!/usr/bin/env python3
"""Synthesize Zhuang speech with facebook/mms-tts-zyb (CC-BY-NC-4.0)."""
import json, pathlib, time
import torch
import numpy as np
import soundfile as sf
from transformers import VitsModel, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPLITS = ROOT / 'data/splits'
WAV_ROOT = ROOT / 'data/synth_zyb'
SR = 16000  # we'll resample to 16k for ASR

def load_jsonl(p):
    rows = []
    with open(p, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def synthesize_split(name, model, tokenizer, device):
    rows = load_jsonl(SPLITS / f'{name}.jsonl')
    out_dir = WAV_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    t0 = time.time()
    for i, r in enumerate(rows):
        wav_path = out_dir / f"{r['id']}.wav"
        if not wav_path.exists():
            inputs = tokenizer(r['za'], return_tensors='pt')
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                # fixed seed for reproducibility per utterance id
                seed = abs(hash(r['id'])) % (2**31)
                torch.manual_seed(seed)
                wav = model(**inputs).waveform
            audio = wav.squeeze().cpu().numpy().astype(np.float32)
            # model SR is usually 16000 for MMS-TTS
            native_sr = model.config.sampling_rate
            if native_sr != SR:
                import librosa
                audio = librosa.resample(audio, orig_sr=native_sr, target_sr=SR)
            peak = np.max(np.abs(audio)) + 1e-8
            audio = audio / peak * 0.9
            sf.write(str(wav_path), audio, SR)
        else:
            info = sf.info(str(wav_path))
            audio_dur = info.frames / info.samplerate
            native_sr = SR
            # duration for manifest only
            audio = None
        if audio is None:
            info = sf.info(str(wav_path))
            dur = info.frames / float(info.samplerate)
        else:
            dur = len(audio) / float(SR)
        manifest.append({
            **r,
            'audio': str(wav_path.relative_to(ROOT)),
            'duration_sec': round(dur, 3),
            'sampling_rate': SR,
        })
        if (i + 1) % 20 == 0 or i == 0:
            elapsed = time.time() - t0
            print(f'[{name}] {i+1}/{len(rows)} elapsed={elapsed:.1f}s last_dur={manifest[-1]["duration_sec"]}s', flush=True)
    man_path = WAV_ROOT / f'{name}_manifest.jsonl'
    man_path.write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in manifest) + '\n', encoding='utf-8')
    total_dur = sum(x['duration_sec'] for x in manifest)
    print(f'[{name}] done n={len(manifest)} hours={total_dur/3600:.3f}', flush=True)
    return manifest

def main():
    device = torch.device('cpu')
    print('Loading mms-tts-zyb...', flush=True)
    model = VitsModel.from_pretrained('facebook/mms-tts-zyb', cache_dir=str(ROOT / 'models/hf'))
    tokenizer = AutoTokenizer.from_pretrained('facebook/mms-tts-zyb', cache_dir=str(ROOT / 'models/hf'))
    model = model.to(device).eval()
    print('sampling_rate', model.config.sampling_rate, flush=True)
    for split in ['test', 'train']:
        synthesize_split(split, model, tokenizer, device)

if __name__ == '__main__':
    main()
