from transformers import AutoTokenizer, AutoModelForSequenceClassification

path_roberta = r"C:\Users\HOSEIN\PycharmProjects\PolySentiment\app\models\roberta_english"

roberta_tokenizer = AutoTokenizer.from_pretrained(path_roberta,
                                                  local_files_only=True)
roberta_model = AutoModelForSequenceClassification.from_pretrained(path_roberta,
                                                                   local_files_only=True)
