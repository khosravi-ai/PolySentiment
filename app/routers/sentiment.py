from fastapi import APIRouter, HTTPException
from app.preprocessing.preprocessing import preprocess
from app.models.bert_loader import bert_model, bert_tokenizer
from app.models.roberta_loader import roberta_model, roberta_tokenizer
import torch
import torch.nn.functional as F
from app.schema.predict import RobertaOutput, BertOutput

router = APIRouter(prefix="/sentiment", tags=["sentiment"])

@router.post("/")
async def sentiment(text: str):
    text_code = preprocess(text)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if text_code["language"] is None:
        raise HTTPException(
            status_code=400,
            detail="Language not recognized"
        )

    elif text_code["language"] == "en":
        roberta_model.to(device)
        roberta_model.eval()
        input_token = roberta_tokenizer(text_code["text"].lower(),
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = roberta_model(**input_token)


        scores = F.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(scores, dim=-1).item()
        labels = roberta_model.config.id2label
        sentiment_label = labels[predicted_class]
        confidence = scores[0][predicted_class].item()
        label = "positive" if predicted_class == 2 else "negative" if predicted_class == 0 else "neutral"

        return RobertaOutput(
            sentiment=sentiment_label,
            score=round(confidence, 4),
            label=label
        )

    else:
        bert_model.to(device)
        bert_model.eval()
        input_token = bert_tokenizer(text_code["text"].lower(),
            truncation=True,
            max_length=512,
            padding="max_length",
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = bert_model(**input_token)

        scores = F.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(scores, dim=-1).item()
        confidence = scores[0][predicted_class].item()

        stars = predicted_class + 1
        label = "positive" if stars >= 4 else "negative" if stars <= 2 else "neutral"

        return BertOutput(
            sentiment=label,
            score=round(confidence, 4),
            stars=stars
        )
