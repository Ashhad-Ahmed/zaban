# Zaban

**Offline neural machine translation for English, Urdu and Roman Urdu.**

Zaban (زبان, "language") is a local, CPU-only translator. Models are downloaded once on first use; after that every translation, speech-to-text and text-to-speech request stays on your own machine. No API keys, no cloud calls, no GPU required.

![Zaban interface](docs/screenshot.jpg)

▶️ **Demo video:** [docs/zaban-demo.mp4](docs/zaban-demo.mp4)

---

## Features

- **Five translation directions** — English ⇄ Urdu, English ⇄ Roman Urdu, and Urdu script → Roman Urdu.
- **Alternative wording** — up to two extra beam-search candidates per sentence (English ⇄ Urdu).
- **Meaning check** — back-translates the output into English so you can compare it with the source.
- **Cross-script beam selection** — for English → Urdu, each Urdu candidate is checked against an independent Roman Urdu model and a better beam is picked only on a strong match.
- **Sentence-by-sentence breakdown** of every translation.
- **Voice input** — speak instead of typing (Whisper tiny via CTranslate2).
- **Listen** — text-to-speech for Urdu and English output (Meta MMS-TTS).
- **Fast on CPU** — CTranslate2 int8 models and dynamic int8 quantization for the PyTorch model.
- **Clean web UI** with right-to-left Urdu rendering, dark mode and keyboard shortcuts (`Ctrl + Enter` to translate).

## Models

| Direction | Engine |
| --- | --- |
| English → Urdu | [Helsinki-NLP OPUS-MT en-ur](https://huggingface.co/Helsinki-NLP/opus-mt-en-ur) via CTranslate2 (optional: [NLLB-200 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)) |
| Urdu → English | [Helsinki-NLP OPUS-MT ur-en](https://huggingface.co/Helsinki-NLP/opus-mt-ur-en) via CTranslate2 |
| English → Roman Urdu | [hasyarshad/roman-urdu-translator](https://huggingface.co/hasyarshad/roman-urdu-translator) |
| Roman Urdu → English | Reverse direction of the same Roman Urdu model |
| Urdu → Roman Urdu script | Word map shipped with the Roman Urdu model, with a character-level fallback |
| Speech to text | [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) via CTranslate2 |
| Text to speech | [facebook/mms-tts-urd-script_arabic](https://huggingface.co/facebook/mms-tts-urd-script_arabic), [facebook/mms-tts-eng](https://huggingface.co/facebook/mms-tts-eng) |

## Project structure

```
zaban/
├── pipeline.py          # Translation, STT and TTS pipeline (model loading, beams, scoring)
├── server.py            # FastAPI app: /api/translate, /api/stt, /api/tts + static UI
├── eval.py              # BLEU / chrF evaluation for English → Urdu
├── setup_hasy.py        # Downloads the Roman Urdu model
├── requirements.txt
├── static/index.html    # Browser interface
├── tests/               # Unit tests for the pipeline
├── examples/            # Sample input text
└── docs/                # Project report, design notes, demo video, screenshot
```

## Getting started

Requires **Python 3.10+** and a CPU build of PyTorch.

```powershell
# Windows PowerShell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python setup_hasy.py
uvicorn server:app --port 8000
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python setup_hasy.py
uvicorn server:app --port 8000
```

Open **http://localhost:8000**. The first request for each direction takes longer while its model downloads, converts to int8 and loads.

### Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `ZABAN_EN_UR` | `opus` | Set to `nllb` to use NLLB-200 for English → Urdu (uses more memory; check its licence before commercial use). |
| `ZABAN_CPU_THREADS` | `2` | Inference threads (1–4). |

## API

### `POST /api/translate`

```json
{
  "text": "My name is Ali and I live in Karachi.",
  "mode": "en2ur",
  "alternatives": true,
  "review": true
}
```

`mode` is one of `en2ur`, `ur2en`, `en2roman`, `roman2en`, `ur2roman`. The response contains translation `cards`, per-sentence `pairs` (optionally with `alternatives` and `back_translation`), the active mode and elapsed time in milliseconds. Input is limited to 6,000 characters and 60 sentences; unsupported option/direction combinations return HTTP 400.

### `POST /api/stt?mode=en2ur`

Send a WAV recording as the request body; returns the transcribed text.

### `POST /api/tts`

```json
{ "text": "میرا نام علی ہے", "lang": "ur" }
```

Returns a WAV audio file.

## Evaluation & tests

`eval.py` scores English → Urdu with BLEU and chrF on a tab-separated file (`English<TAB>reference Urdu` per line). `--compare` measures the baseline against cross-script beam selection:

```bash
python eval.py test.tsv
python eval.py test.tsv --compare
```

Run the unit tests with:

```bash
python -m pytest tests
```

## Limitations

- Translation quality has not been benchmarked against commercial translators.
- Alternatives are model candidates, not verified improvements; back translation can reveal meaning drift but can also miss errors.
- Names, numbers, idioms and long sentences still need human review.
- Unseen words in Urdu → Roman Urdu fall back to character mapping, which can give rough spellings.
- Check the licences of the downloaded models before redistributing them.

## Documentation

The full project report is in [docs/Zaban_Project_Documentation.pdf](docs/Zaban_Project_Documentation.pdf).

## Author

**Ashhad Ahmed Siddiqi**
[GitHub](https://github.com/Ashhad-Ahmed) · [LinkedIn](https://www.linkedin.com/in/ashhad-ahmed-siddiqi)

## Acknowledgements

[hasyarshad's Roman Urdu translator](https://huggingface.co/hasyarshad/roman-urdu-translator), [Helsinki-NLP OPUS-MT](https://huggingface.co/Helsinki-NLP), [Meta NLLB](https://huggingface.co/facebook/nllb-200-distilled-600M), [Meta MMS](https://huggingface.co/facebook/mms-tts-eng), [OpenAI Whisper](https://huggingface.co/openai/whisper-tiny) and [CTranslate2](https://opennmt.net/CTranslate2/).

## License

Released under the [MIT License](LICENSE).
