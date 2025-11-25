from pydantic import BaseModel

class BertOutput(BaseModel):
    sentiment: str
    score: float
    stars: int

class RobertaOutput(BaseModel):
    sentiment: str
    score: float
    label: str

