import os
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pipeline import Pipe

pipe = Pipe()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=pipe.warmup, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)


class Req(BaseModel):
    text: str
    mode: str = "en2ur"
    alternatives: bool = False
    review: bool = False


class TtsReq(BaseModel):
    text: str
    lang: str = "ur"


@app.post("/api/translate")
def translate(r: Req):
    if not r.text.strip() or len(r.text) > 6000:
        raise HTTPException(400, "Enter 1-6000 characters.")
    if r.mode not in ("en2ur", "ur2en", "en2roman", "roman2en", "ur2roman"):
        raise HTTPException(400, "Unknown mode.")
    try:
        return pipe.run(r.text, r.mode, r.alternatives, r.review)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.post("/api/tts")
def speak(r: TtsReq):
    try:
        wav_bytes = pipe.tts(r.text, r.lang)
        return Response(content=wav_bytes, media_type="audio/wav")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.post("/api/stt")
async def transcribe(request: Request, mode: str = "en2ur"):
    wav_bytes = await request.body()
    try:
        return pipe.stt(wav_bytes, mode)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(503, str(e))


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True))
