#!/usr/bin/env python3
"""
Fine-tune MMS-1B language adapter on synthetic Zhuang (zyb) data — CPU-friendly:
freeze base, train only adapter + lm_head related params when possible.
"""
import json, pathlib, math, time, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from textnorm import norm_text
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2ForCTC, AutoProcessor, get_linear_schedule_with_warmup

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs' / 'mms_zyb_ft_20261206'
RUN.mkdir(parents=True, exist_ok=True)

SEED = 20261206
EPOCHS = 3
BATCH = 1
GRAD_ACCUM = 8
LR = 1e-3
MAX_TRAIN = 200
EVAL_EVERY = 50  # steps
MAX_AUDIO_SEC = 12.0

def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)

def load_jsonl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


class ManifestDS(Dataset):
    def __init__(self, manifest, processor, max_sec=MAX_AUDIO_SEC, max_n=None):
        self.rows = load_jsonl(manifest)
        if max_n is not None:
            self.rows = self.rows[:max_n]
        self.processor = processor
        self.max_sec = max_sec
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        r = self.rows[idx]
        audio, sr = sf.read(str(ROOT / r['audio']), dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000
        max_len = int(self.max_sec * sr)
        if len(audio) > max_len:
            audio = audio[:max_len]
        text = norm_text(r['za'])
        return {'audio': audio, 'text': text, 'id': r['id']}

def collate(batch, processor):
    audios = [b['audio'] for b in batch]
    texts = [b['text'] for b in batch]
    # modern API: audio + text together
    try:
        inputs = processor(audios, text=texts, sampling_rate=16000, return_tensors='pt', padding=True)
    except TypeError:
        inputs = processor(audios, sampling_rate=16000, return_tensors='pt', padding=True)
        labels = processor.tokenizer(texts, return_tensors='pt', padding=True).input_ids
        inputs['labels'] = labels
    if 'labels' in inputs:
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0
        labels = inputs['labels'].clone()
        labels[labels == pad_id] = -100
        inputs['labels'] = labels
    return inputs

def freeze_except_adapter(model):
    for n, p in model.named_parameters():
        p.requires_grad = False
    trainable = []
    for n, p in model.named_parameters():
        # adapter layers + lm_head typically named with adapter / lm_head
        if ('adapter' in n) or ('lm_head' in n):
            p.requires_grad = True
            trainable.append(n)
    # if nothing matched (unexpected), unfreeze last few layers as fallback
    if not trainable:
        for n, p in model.named_parameters():
            if any(k in n for k in ['lm_head', 'projector', 'feature_projection']):
                p.requires_grad = True
                trainable.append(n)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f'trainable params {n_train}/{n_all} ({100*n_train/n_all:.3f}%) names={len(trainable)}', flush=True)
    return trainable

@torch.no_grad()
def quick_eval(model, processor, loader, device, limit=40):
    from jiwer import cer
    model.eval()
    refs, hyps = [], []
    n = 0
    for batch in loader:
        input_values = batch['input_values'].to(device)
        logits = model(input_values).logits
        pred_ids = torch.argmax(logits, dim=-1)
        for i in range(pred_ids.size(0)):
            hyp = processor.decode(pred_ids[i])
            # reconstruct ref from labels
            lab = batch['labels'][i]
            lab = lab[lab != -100]
            ref = processor.decode(lab, group_tokens=False)
            # decode labels without CTC grouping carefully:
            ref = processor.tokenizer.decode(lab.tolist(), group_tokens=False)
            refs.append(norm_text(ref))
            hyps.append(norm_text(hyp))
            n += 1
            if n >= limit:
                break
        if n >= limit:
            break
    model.train()
    if not refs:
        return 1.0
    return float(cer(refs, hyps))

def main():
    set_seed(SEED)
    device = torch.device('cpu')
    cache = str(ROOT / 'models/hf')
    model_id = 'facebook/mms-1b-all'
    print('Loading', model_id, flush=True)
    processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache)
    model = Wav2Vec2ForCTC.from_pretrained(model_id, cache_dir=cache)
    model.load_adapter('zyb')
    processor.tokenizer.set_target_lang('zyb')
    # ensure pad
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token or '[PAD]'
        if model.config.pad_token_id is None:
            model.config.pad_token_id = processor.tokenizer.pad_token_id

    trainable = freeze_except_adapter(model)
    model.to(device)
    model.train()

    train_ds = ManifestDS(ROOT / 'data/synth_zyb/train_manifest.jsonl', processor, max_n=MAX_TRAIN)
    test_ds = ManifestDS(ROOT / 'data/synth_zyb/test_manifest.jsonl', processor)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                              collate_fn=lambda b: collate(b, processor), num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             collate_fn=lambda b: collate(b, processor), num_workers=0)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    steps_per_epoch = math.ceil(len(train_ds) / BATCH)
    total_steps = steps_per_epoch * EPOCHS // GRAD_ACCUM
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)

    history = []
    global_step = 0
    opt.zero_grad()
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        losses = []
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / GRAD_ACCUM
            loss.backward()
            losses.append(out.loss.item())
            if step % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                global_step += 1
                if global_step % 20 == 0:
                    print(f'epoch {epoch} step {global_step} loss={np.mean(losses[-GRAD_ACCUM:]):.4f} elapsed={time.time()-t0:.1f}s', flush=True)
                if global_step % EVAL_EVERY == 0:
                    cer_v = quick_eval(model, processor, test_loader, device, limit=40)
                    print(f'  eval CER~{cer_v:.4f} ({100*cer_v:.2f}%)', flush=True)
                    history.append({'step': global_step, 'epoch': epoch, 'cer_approx': cer_v, 'loss': float(np.mean(losses[-50:]))})
        # epoch end eval
        cer_v = quick_eval(model, processor, test_loader, device, limit=80)
        print(f'EPOCH {epoch} done mean_loss={np.mean(losses):.4f} CER~{cer_v:.4f}', flush=True)
        history.append({'step': global_step, 'epoch': epoch, 'cer_approx': cer_v, 'loss': float(np.mean(losses)), 'epoch_end': True})
        # save trainable state
        state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
        torch.save(state, RUN / f'adapter_epoch{epoch}.pt')

    # final save
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(state, RUN / 'adapter_final.pt')
    # also full state_dict of trainable for eval script
        # Better: save only requires_grad keys already in adapter_final.pt
    meta = {
        'seed': SEED, 'epochs': EPOCHS, 'batch': BATCH, 'grad_accum': GRAD_ACCUM, 'lr': LR,
        'base_model': model_id, 'adapter_init': 'zyb',
        'train_manifest': 'data/synth_zyb/train_manifest.jsonl',
        'history': history,
        'trainable_param_names_count': len(trainable),
    }
    (RUN / 'train_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print('saved to', RUN, flush=True)

if __name__ == '__main__':
    main()
