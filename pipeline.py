"""Zaban (CPU only).
  EN -> Roman Urdu : hasyarshad/roman-urdu-translator (81M, custom PyTorch; optional torch int8 dynamic quantization)
  EN -> Urdu       : opus-mt-en-ur (default) or NLLB-200-600M (ZABAN_EN_UR=nllb), both CTranslate2 int8
  UR -> EN         : opus-mt-ur-en, CTranslate2 int8
Run `python setup_hasy.py` once before starting the server."""
import importlib.util
import io
import json
import gc
import os, re, subprocess, sys, time, unicodedata, warnings, wave
from difflib import SequenceMatcher
from threading import RLock
import ctranslate2
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
HASY = os.path.join(ROOT, "vendor", "rut")
MODELS = {"opus_en_ur": ("Helsinki-NLP/opus-mt-en-ur", "ct2_opus_en_ur"),
          "opus_ur_en": ("Helsinki-NLP/opus-mt-ur-en", "ct2_opus_ur_en"),
          "nllb": ("facebook/nllb-200-distilled-600M", "ct2_nllb_600m")}
TTS_MODELS = {"ur": "facebook/mms-tts-urd-script_arabic",
              "en": "facebook/mms-tts-eng"}
STT_MODEL = ("openai/whisper-tiny", "ct2_whisper_tiny")
ROMAN_DIGRAPHS = (("aa", "آ"), ("kh", "خ"), ("sh", "ش"), ("ch", "چ"), ("gh", "غ"),
                  ("ph", "پھ"), ("bh", "بھ"), ("th", "تھ"), ("dh", "دھ"), ("rh", "ڑھ"), ("zh", "ژ"))
ROMAN_CHARS = str.maketrans({"a": "ا", "b": "ب", "c": "ک", "d": "د", "e": "ے", "f": "ف", "g": "گ",
                             "h": "ہ", "i": "ی", "j": "ج", "k": "ک", "l": "ل", "m": "م", "n": "ن",
                             "o": "و", "p": "پ", "q": "ق", "r": "ر", "s": "س", "t": "ت", "u": "و",
                             "v": "و", "w": "و", "x": "کس", "y": "ی", "z": "ز"})
TH = max(1, min(4, int(os.environ.get("ZABAN_CPU_THREADS", "2"))))
PROPER_WORD = re.compile(r"\b[A-Z][a-z]+\b")
COMMON_STARTS = frozenset({"A", "An", "And", "Are", "Can", "Do", "Does", "For", "From",
                           "He", "Her", "His", "How", "I", "If", "In", "Is", "It", "Its",
                           "My", "Our", "Please", "She", "That", "The", "Their", "There",
                           "These", "They", "This", "Those", "To", "We", "What", "When",
                           "Where", "Who", "Why", "Will", "You", "Your"})
MAP = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ہ", "ۃ": "ہ", "ﷲ": "اللہ"})


def split_sentences(text):
    try:
        import nltk
        nltk.data.find("tokenizers/punkt_tab")
        return [s for s in nltk.sent_tokenize(text) if s.strip()]
    except Exception:  # offline fallback
        return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def split_urdu(text):
    return [s for s in re.split(r"(?<=[۔.!?؟])\s+", text.strip()) if s]


def normalize_ur(t):
    t = unicodedata.normalize("NFKC", t).translate(MAP)  # NFKC repairs Arabic presentation forms
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"(?<=[\u0600-\u06ff])\s*\.(?=\s|$)", "۔", t)
    return re.sub(r"\s+", " ", re.sub(r"\s+([۔،؟!])", r"\1", t)).strip()


def _format_roman(source_en, roman_text):
    text = roman_text.strip()
    if not text:
        return text
    proper = {w.casefold(): w for i, w in enumerate(PROPER_WORD.findall(source_en))
              if i > 0 or w not in COMMON_STARTS}
    if proper:
        text = re.sub(r"\b[a-zA-Z]+\b", lambda m: proper.get(m.group(0).casefold(), m.group(0)), text)
    return text[0].upper() + text[1:]


class Pipe:
    def __init__(self):
        self._m, self._hasy, self._transliterator = {}, None, None
        self._tts, self._stt, self._audio_cache = {}, None, {}
        self._roman_to_urdu = None
        self._lock = RLock()
        self.en_ur_engine = os.environ.get("ZABAN_EN_UR", "opus")

    def _drop_mt(self):
        self._m.clear()
        gc.collect()

    def _drop_roman(self):
        self._hasy = None
        gc.collect()

    def _load(self, key):
        if key not in self._m:
            if key == "nllb" or "nllb" in self._m:
                self._drop_mt()
                self._drop_roman()
            name, out = MODELS[key]; out = os.path.join(ROOT, out)
            if not os.path.isfile(os.path.join(out, "model.bin")):  # one-time download + int8 conversion
                try:
                    subprocess.run(["ct2-transformers-converter", "--model", name, "--output_dir", out,
                                    "--quantization", "int8", "--force"], check=True)
                except subprocess.CalledProcessError as error:
                    raise RuntimeError("Model download or conversion failed. Check the connection and try again.") from error
            kw = {"src_lang": "eng_Latn"} if key == "nllb" else {}
            try:
                tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True, **kw)
            except OSError:
                tokenizer = AutoTokenizer.from_pretrained(name, **kw)
            self._m[key] = (tokenizer,
                            ctranslate2.Translator(out, device="cpu", intra_threads=TH))
        return self._m[key]

    def _mt(self, key, sents, prefix=None, hypotheses=1):
        if not sents:
            return []
        tok, tr = self._load(key)
        src = [tok.convert_ids_to_tokens(tok(s, truncation=True, max_length=256).input_ids) for s in sents]
        out = tr.translate_batch(src, beam_size=4, max_decoding_length=256,
                                 repetition_penalty=1.15, no_repeat_ngram_size=3,
                                 num_hypotheses=hypotheses,
                                 target_prefix=[[prefix]] * len(src) if prefix else None)
        cut = 1 if prefix else 0
        decoded = [[tok.decode(tok.convert_tokens_to_ids(h[cut:]), skip_special_tokens=True).strip()
                    for h in o.hypotheses] for o in out]
        return decoded if hypotheses > 1 else [row[0] for row in decoded]

    def en_ur(self, sents, hypotheses=1):
        if self.en_ur_engine == "nllb":
            return self._mt("nllb", sents, "urd_Arab", hypotheses)
        return self._mt("opus_en_ur", sents, hypotheses=hypotheses)

    def ur_en(self, sents, hypotheses=1):
        return self._mt("opus_ur_en", sents, hypotheses=hypotheses)

    def _roman_model(self):
        if self._hasy is None:
            if not os.path.isdir(os.path.join(HASY, "export")):
                raise RuntimeError("Run `python setup_hasy.py` first (downloads the hasyarshad model).")
            import torch
            torch.set_num_threads(TH)
            if HASY not in sys.path:
                sys.path.append(HASY)
            from serve import Translator  # their code; weights load with weights_only=True
            self._hasy = Translator(os.path.join(HASY, "export"), device="cpu")
            try:  # int8 dynamic quantization of Linear layers; skip silently if unsupported
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    self._hasy.model = torch.ao.quantization.quantize_dynamic(self._hasy.model, {torch.nn.Linear}, dtype=torch.qint8)
            except Exception as e:
                print("[zaban] int8 quantization skipped:", e)
        return self._hasy

    def en_roman(self, sents):
        model = self._roman_model()
        return [_format_roman(s, model.translate(s, "ur")) for s in sents]

    def roman_en(self, sents):
        model = self._roman_model()
        return [model.translate(s, "en") for s in sents]

    def _ensure_transliterator(self):
        if self._transliterator is None:
            path = os.path.join(HASY, "export", "roman_urdu_map.json")
            if not os.path.isfile(path):
                raise RuntimeError("Run `python setup_hasy.py` first (downloads the Roman Urdu map).")
            spec = importlib.util.spec_from_file_location("zaban_urdu", os.path.join(HASY, "urdu.py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with open(path, encoding="utf-8") as handle:
                word_map = json.load(handle)
            self._roman_to_urdu = {}
            for ur_word, ro_word in word_map.items():
                self._roman_to_urdu.setdefault(ro_word, ur_word)
            self._transliterator = (module, module.RomanUrduTransliterator(word_map))
        return self._transliterator

    def ur_roman(self, sents):
        module, engine = self._ensure_transliterator()
        return [engine.transliterate(module.normalize_urdu(s)) for s in sents]

    def roman_to_ur_script(self, text):
        if re.search(r"[\u0600-\u06ff]", text):
            return normalize_ur(text)
        try:
            self._ensure_transliterator()
        except RuntimeError:
            self._roman_to_urdu = {}

        def _convert_word(match):
            word = match.group(0).casefold()
            if self._roman_to_urdu and word in self._roman_to_urdu:
                return self._roman_to_urdu[word]
            out = word
            for dg, ur_dg in ROMAN_DIGRAPHS:
                out = out.replace(dg, ur_dg)
            return out.translate(ROMAN_CHARS)

        return normalize_ur(re.sub(r"[A-Za-z]+", _convert_word, text))

    def _load_tts(self, lang_key):
        if lang_key not in self._tts:
            import torch
            torch.set_num_threads(TH)
            from transformers import VitsModel
            name = TTS_MODELS[lang_key]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                try:
                    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
                    model = VitsModel.from_pretrained(name, local_files_only=True).eval()
                except OSError:
                    tok = AutoTokenizer.from_pretrained(name)
                    model = VitsModel.from_pretrained(name).eval()
            self._tts[lang_key] = (tok, model)
        return self._tts[lang_key]

    def tts(self, text, lang="ur"):
        clean = (text or "").strip()
        if not clean or len(clean) > 1200:
            raise ValueError("Audio pronunciation supports 1–1,200 characters.")
        if lang not in ("ur", "roman", "en"):
            raise ValueError("Unsupported pronunciation language.")
        cache_key = (lang, clean)
        if cache_key in self._audio_cache:
            return self._audio_cache[cache_key]
        with self._lock:
            if cache_key in self._audio_cache:
                return self._audio_cache[cache_key]
            import numpy as np
            import torch
            if lang == "roman" or (lang == "ur" and not re.search(r"[\u0600-\u06ff]", clean)):
                synth_text = self.roman_to_ur_script(clean)
                lang_key = "ur"
            elif lang == "ur":
                synth_text = normalize_ur(clean)
                lang_key = "ur"
            else:
                synth_text = clean
                lang_key = "en"
            tok, model = self._load_tts(lang_key)
            inputs = tok(synth_text, return_tensors="pt")
            if inputs["input_ids"].shape[1] == 0:
                raise ValueError("No pronounceable tokens found in text.")
            with torch.no_grad():
                waveform = model(**inputs).waveform[0].cpu().numpy()
            pcm = (np.clip(waveform, -1.0, 1.0) * 32767.0).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(model.config.sampling_rate))
                wf.writeframes(pcm.tobytes())
            wav_bytes = buf.getvalue()
            if len(self._audio_cache) >= 32:
                self._audio_cache.pop(next(iter(self._audio_cache)))
            self._audio_cache[cache_key] = wav_bytes
            return wav_bytes

    def _load_stt(self):
        if self._stt is None:
            from transformers import WhisperProcessor
            name, out_dir = STT_MODEL
            out = os.path.join(ROOT, out_dir)
            if not os.path.isfile(os.path.join(out, "model.bin")):
                subprocess.run(["ct2-transformers-converter", "--model", name, "--output_dir", out,
                                "--quantization", "int8", "--force"], check=True)
            try:
                proc = WhisperProcessor.from_pretrained(name, local_files_only=True)
            except OSError:
                proc = WhisperProcessor.from_pretrained(name)
            whisper = ctranslate2.models.Whisper(out, device="cpu", intra_threads=TH)
            self._stt = (proc, whisper)
        return self._stt

    def stt(self, wav_bytes, mode="en2ur"):
        if not wav_bytes or len(wav_bytes) < 64:
            raise ValueError("No audio captured. Speak near the microphone and try again.")
        if mode not in ("en2ur", "ur2en", "en2roman", "roman2en", "ur2roman"):
            raise ValueError("Unknown translation mode.")
        import numpy as np
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
        except Exception as error:
            raise ValueError("Unsupported audio format.") from error
        if sampwidth == 2:
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError("Unsupported PCM sample width.")
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
        if audio.size < 800:
            raise ValueError("Recording was too short. Speak a phrase and try again.")
        if sr != 16000:
            target_len = int(round(audio.size * 16000 / sr))
            audio = np.interp(
                np.linspace(0.0, 1.0, target_len, endpoint=False),
                np.linspace(0.0, 1.0, audio.size, endpoint=False),
                audio,
            ).astype(np.float32)
        with self._lock:
            proc, whisper = self._load_stt()
            feats = proc(audio, sampling_rate=16000, return_tensors="np").input_features
            ur_speech = mode in ("ur2en", "ur2roman", "roman2en")
            lang_tok = "<|ur|>" if ur_speech else "<|en|>"
            prompt = proc.tokenizer.convert_tokens_to_ids(
                ["<|startoftranscript|>", lang_tok, "<|transcribe|>", "<|notimestamps|>"]
            )
            result = whisper.generate(ctranslate2.StorageView.from_array(feats), [prompt], beam_size=2)
            text = proc.decode(result[0].sequences_ids[0], skip_special_tokens=True).strip()
            if mode == "roman2en" and re.search(r"[\u0600-\u06ff]", text):
                text = self.ur_roman([normalize_ur(text)])[0]
            elif mode in ("ur2en", "ur2roman"):
                text = normalize_ur(text)
            return {"text": text, "mode": mode}

    def _repair_proper_nouns(self, en_sent, ur_sent, ro_sent):
        if not re.search(r"[\u0600-\u06ff]", ur_sent):
            return ur_sent
        proper = {w.casefold() for i, w in enumerate(PROPER_WORD.findall(en_sent))
                  if i > 0 or w not in COMMON_STARTS}
        if not proper:
            return ur_sent
        try:
            self._ensure_transliterator()
            ur_tokens = ur_sent.split()
            ur_clean = [re.sub(r"[^a-z0-9]+", "", w.casefold()) for w in self.ur_roman(ur_tokens)]
        except RuntimeError:
            return ur_sent
        ro_clean = [re.sub(r"[^a-z0-9]+", "", w.casefold()) for w in ro_sent.split()]
        changed = False
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, ur_clean, ro_clean, autojunk=False).get_opcodes():
            if tag == "replace" and (i2 - i1) == (j2 - j1):
                for ui, rj in zip(range(i1, i2), range(j1, j2)):
                    target = ro_clean[rj]
                    if target in proper and ur_clean[ui] != target and target in (self._roman_to_urdu or {}):
                        ur_tokens[ui] = re.sub(r"[\u0600-\u06ff]+", self._roman_to_urdu[target], ur_tokens[ui], count=1)
                        changed = True
        return normalize_ur(" ".join(ur_tokens)) if changed else ur_sent

    def _choose_urdu(self, choices, roman):
        """Use a second model to correct a clear cross-script mismatch only."""
        try:
            readings = self.ur_roman(choices)
        except RuntimeError:
            return 0
        clean = lambda value: re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
        target = clean(roman)
        if not target:
            return 0
        scores = [SequenceMatcher(None, clean(value), target, autojunk=False).ratio()
                  for value in readings]
        best = max(range(len(scores)), key=scores.__getitem__)
        return best if scores[best] >= .92 and scores[best] - scores[0] >= .10 else 0

    def run(self, text, mode="en2ur", alternatives=False, review=False):
        with self._lock:
            return self._run(text, mode, alternatives, review)

    def warmup(self):
        with self._lock:
            try:
                if self.en_ur_engine != "nllb":
                    self._load("opus_en_ur")
                    self._load("opus_ur_en")
                self._roman_model()
                self._ensure_transliterator()
                self._load_tts("ur")
            except Exception:
                pass

    def _run(self, text, mode="en2ur", alternatives=False, review=False):
        t0 = time.perf_counter()
        if mode not in ("en2ur", "ur2en", "en2roman", "roman2en", "ur2roman"):
            raise ValueError("Unknown translation direction.")
        if alternatives and mode not in ("en2ur", "ur2en"):
            raise ValueError("Alternative wording is available for English and Urdu script translation.")
        if review and mode not in ("en2ur", "en2roman"):
            raise ValueError("Meaning check is available for English source text.")
        sents = split_urdu(normalize_ur(text)) if mode in ("ur2en", "ur2roman") else split_sentences(text)
        if len(sents) > 60:
            raise ValueError("Use 60 sentences or fewer per request.")
        if mode == "ur2en":
            ur = sents
            choices = self.ur_en(ur, 3) if alternatives else None
            en = [row[0] for row in choices] if choices else self.ur_en(ur)
            cards = [("English", " ".join(en), False)]
            pairs = [{"en": e, "ur": u, "roman": "",
                      "alternatives": list(dict.fromkeys(x for x in row[1:] if x != e)) if choices else []}
                     for e, u, row in zip(en, ur, choices or [[] for _ in ur])]
        elif mode == "ur2roman":
            ur = sents; ro = self.ur_roman(ur)
            cards = [("Roman Urdu", " ".join(ro), False)]
            pairs = [{"en": "", "ur": u, "roman": r} for u, r in zip(ur, ro)]
        elif mode == "roman2en":
            s = sents; en = self.roman_en(s)
            cards = [("English", " ".join(en), False)]
            pairs = [{"en": e, "ur": "", "roman": r} for e, r in zip(en, s)]
        elif mode == "en2roman":
            s = sents; ro = self.en_roman(s)
            cards = [("Roman Urdu", " ".join(ro), False)]
            pairs = [{"en": e, "ur": "", "roman": r} for e, r in zip(s, ro)]
            if review:
                for pair, back in zip(pairs, self.roman_en(ro)):
                    pair["back_translation"] = back
        else:  # en2ur: Urdu script from the MT model, Roman Urdu from the hasyarshad model
            s = sents
            if self.en_ur_engine == "nllb":
                self._drop_roman()
            choices = [[normalize_ur(x) for x in row] for row in self.en_ur(s, 3)]
            if self.en_ur_engine == "nllb":
                self._drop_mt()
            ro = self.en_roman(s)
            selected = [self._choose_urdu(row, roman) for row, roman in zip(choices, ro)]
            choices = [[self._repair_proper_nouns(e, cand, r) for cand in row]
                       for e, row, r in zip(s, choices, ro)]
            ur = [row[index] for row, index in zip(choices, selected)]
            cards = [("Urdu", " ".join(ur), True), ("Roman Urdu", " ".join(ro), False)]
            pairs = [{"en": e, "ur": u, "roman": r,
                      "alternatives": list(dict.fromkeys(x for x in row if x != u)) if alternatives else [],
                      "cross_script_selection": index != 0}
                     for e, u, r, row, index in zip(s, ur, ro, choices, selected)]
            if review:
                for pair, back in zip(pairs, self.ur_en(ur)):
                    pair["back_translation"] = back
        return {"cards": [{"title": a, "text": b, "rtl": c} for a, b, c in cards], "pairs": pairs,
                "ms": round((time.perf_counter() - t0) * 1000), "mode": mode,
                "alternatives": alternatives, "review": review}
