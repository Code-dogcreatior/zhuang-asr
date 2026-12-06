# 壮语 ASR 微调（MMS-1B + zyb）

基于 Meta [MMS-1B-ALL](https://huggingface.co/facebook/mms-1b-all) 的邕北壮语（`zyb`）适配器，在合成壮语语音上做了小规模微调。训练脚本在本仓库；微调后的适配器权重发在 Hugging Face（上传完成后会把链接补在这里）。

**这是合成测试结果，不能当成真实母语者录音的准确率。**

## 结果（2026-12-06）

固定测试集 80 句，种子 `20261206`。主指标为 CER（标准壮文拉丁字母，小写，去标点/数字）。

| 设置 | CER% | WER% |
|------|------|------|
| 训练前：MMS-1B + `zyb` | 10.84 | 48.55 |
| 微调后 epoch2（推荐） | **9.74** | 46.42 |
| 微调后 epoch3 | 9.81 | 45.07 |

训练数据：约 200 句、约 10 分钟，由 [ZhuangBench](https://github.com/luciusssss/ZhuangBench)（MIT）文本经 [mms-tts-zyb](https://huggingface.co/facebook/mms-tts-zyb) 合成。未找到可公开下载的真实壮语对齐录音。

详细说明见 [`docs/report-20261206.md`](docs/report-20261206.md)。

## 复现

需要 Python 3.10+，CPU 即可（无 GPU 时只训适配器）。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/01_prepare_split.py
python scripts/02_synthesize.py
python scripts/03_eval_asr.py --manifest data/synth_zyb/test_manifest.jsonl --out runs/baseline.json --tag baseline
python scripts/04_finetune_adapter.py
python scripts/03_eval_asr.py --manifest data/synth_zyb/test_manifest.jsonl --out runs/ft.json --tag ft --adapter_path path/to/adapter_epoch2.pt
```

第一次运行会下载 MMS 基座和 TTS，体积较大。

## 许可

- 本仓库训练与评测脚本：MIT
- MMS 基座、TTS 以及由此得到的适配器权重：[CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/)，商用需另行授权
- ZhuangBench 文本：MIT
