
---

# PolySentiment

PolySentiment is a lightweight and fast multilingual sentiment analysis service built with **FastAPI**.
The API automatically detects the language of the input text and routes it to the appropriate model:

* **RoBERTa** for **English**
* **Multilingual BERT** for all other languages

The system returns sentiment prediction along with confidence scores, and is optimized for local or GPU-based execution.

---

## Features

* Automatic language detection
* 512-token limit enforced with `tiktoken` (`cl100k_base`)
* RoBERTa model for English sentiment analysis
* Multilingual BERT model for non-English input
* Clean JSON-based responses using Pydantic
* GPU support (CUDA if available)
* Fully built on FastAPI with automatic docs (`/docs` and `/redoc`)

---

## Requirements

Install dependencies (example):

```
fastapi
uvicorn[standard]
transformers
torch
tiktoken
langdetect
pydantic
```

---

## Project Structure

```
PolySentiment/
├─ app/
│  ├─ main.py                    # FastAPI app
│  ├─ routers/
│  │  └─ sentiment.py            # /sentiment endpoint
│  ├─ models/
│  │  ├─ bert_loader.py          # Loads multilingual BERT model
│  │  └─ roberta_loader.py       # Loads RoBERTa model
│  ├─ preprocessing/
│  │  └─ preprocessing.py        # preprocess(text)
│  ├─ schema/
│  │  └─ predict.py              # Pydantic output models
│  └─ ...
├─ models/
│  ├─ bert_multilanguage/        # BERT model files
│  └─ roberta_english/           # RoBERTa model files
├─ requirements.txt
└─ README.md
```

> Model loaders use `local_files_only=True`, so model folders must exist locally.

---

## Installation (Local)

1. Clone the project
2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate    # Linux / macOS
.\.venv\Scripts\activate     # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Place your model files in:

```
app/models/bert_multilanguage
app/models/roberta_english
```

---

## Running the Application

Start the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Once running:

* Swagger UI: `http://localhost:8000/docs`
* Redoc: `http://localhost:8000/redoc`

---

## How It Works

### 1. Input

A `POST /sentiment` request containing a text string.

### 2. Preprocessing

`preprocess(text)` handles:

* Token counting (using tiktoken)
* Lowercasing
* Language detection (`langdetect`)

If text exceeds 512 tokens, a `400` error is raised.

### 3. Model Selection

| Language Detected | Model Used        |
| ----------------- | ----------------- |
| `"en"`            | RoBERTa           |
| Anything else     | Multilingual BERT |

### 4. Prediction

#### RoBERTa Output (English)

Returns:

```
sentiment: raw model label (e.g., LABEL_2)
score: softmax confidence
label: simplified result (positive / neutral / negative)
```

#### BERT Output (Other languages)

Returns:

```
sentiment: positive / neutral / negative
score: softmax confidence
stars: 1–5 scale derived from model class index
```

---

## API Usage

### Example — English text

```bash
curl -X POST "http://localhost:8000/sentiment/" \
     -H "Content-Type: application/json" \
     -d "{\"text\": \"I really love this product!\"}"
```

Possible Response:

```json
{
  "sentiment": "LABEL_2",
  "score": 0.9723,
  "label": "positive"
}
```

---

### Example — Persian or other languages

```bash
curl -X POST "http://localhost:8000/sentiment/" \
     -H "Content-Type: application/json" \
     -d "{\"text\": \"این سرویس فوق العاده است\"}"
```

Possible Response:

```json
{
  "sentiment": "positive",
  "score": 0.8643,
  "stars": 5
}
```

---

### Errors

#### Text exceeds 512 tokens

```json
{
  "detail": "error : your text > 512 token limit."
}
```

#### Language could not be detected

```json
{
  "detail": "Language not recognized"
}
```

---

## Output Models

```python
class BertOutput(BaseModel):
    sentiment: str
    score: float
    stars: int

class RobertaOutput(BaseModel):
    sentiment: str
    score: float
    label: str
```

---

## Troubleshooting

* **Models not loading**
  Ensure the model folders and tokenizer/config files exist locally.
  `local_files_only=True` prevents downloading from the internet.

* **CUDA not detected**
  Check `torch.cuda.is_available()` and ensure compatible GPU and drivers.

* **Language detection failing**
  Very short or ambiguous text may trigger a detection error.

---

## Suggested Improvements

* Batch prediction endpoint
* Model output caching
* Automated tests (unit + integration)
* Docker and CI/CD setup
* Model registry or environment variable-based model paths

---
