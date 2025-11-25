from transformers import AutoTokenizer, AutoModelForSequenceClassification

path_bert = r"C:\Users\HOSEIN\PycharmProjects\PolySentiment\app\models\bert_multilanguage"

bert_tokenizer = AutoTokenizer.from_pretrained(path_bert,
                                               local_files_only=True)
bert_model = AutoModelForSequenceClassification.from_pretrained(path_bert,
                                                                local_files_only=True)
