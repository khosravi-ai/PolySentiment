import tiktoken
from fastapi import HTTPException
from langdetect import detect , DetectorFactory, LangDetectException

DetectorFactory.seed = 0

def preprocess(text : str):
    enc = tiktoken.get_encoding("cl100k_base")
    if len(enc.encode(text)) > 512 :
        raise HTTPException(
        status_code=400,
        detail=f"error : your text > 512 token limit.",
    )

    text = text.lower()

    try:
        code = detect(text)
        return {"language": code, "text": text}
    except LangDetectException:
        return {"language": None, "text": text}

