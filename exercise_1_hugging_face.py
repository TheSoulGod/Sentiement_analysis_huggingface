import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer,DataCollatorWithPadding
from torch.optim import AdamW
import evaluate
data = load_dataset("csv",data_files ={"train": "drugsComTrain_raw.tsv", "test": "drugsComTest_raw.tsv"},delimiter = "\t" )
data_train = data["train"].to_pandas()
data_test = data["test"].to_pandas()
data_train, data_test = data_train.drop(columns = ["Unnamed: 0","date","usefulCount","drugName","condition"]), data_test.drop(columns = ["Unnamed: 0","date","usefulCount","drugName","condition"])
data_train["label"] = (
    data_train["rating"] >= 5.0
).astype(int)
data_test["label"] = (
    data_test["rating"] >= 5.0
).astype(int)
data_train,data_test = data_train.drop(columns = ["rating"]),data_test.drop(columns = ["rating"])
str_columns = ["review"]
for i in range(len(str_columns)):
    data_test[str_columns[i]] = data_test[str_columns[i]].str.lower()
    data_train[str_columns[i]] = data_train[str_columns[i]].str.lower()
data_train,data_test = data_train.dropna(),data_test.dropna()
train_data = Dataset.from_pandas(data_train,preserve_index = False)
test_data = Dataset.from_pandas(data_test,preserve_index = False)
data = DatasetDict({"train":train_data,"test":test_data})
checkpoint = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
def tokenize(x):
    return tokenizer(x["review"],truncation = True)
tokenized_dataset = data.map(tokenize,batched = True)
#preprocessing over now define training args choose model and run

model = AutoModelForSequenceClassification.from_pretrained(checkpoint,num_labels = 2)
data_collator = DataCollatorWithPadding(tokenizer = tokenizer)
trainer_args = TrainingArguments(num_train_epochs = 1,output_dir = "test_trainer",per_device_train_batch_size = 8,per_device_eval_batch_size=8)
trainer = Trainer(model = model,args = trainer_args,train_dataset = tokenized_dataset["train"],eval_dataset=tokenized_dataset["test"],data_collator = data_collator)
trainer.train()
predict = trainer.predict(tokenized_dataset["test"])
preds = np.argmax(predict.predictions, axis = -1)
metric = evaluate.load("accuracy")
acc = metric.compute(predictions=preds, references=predict.label_ids)
print(acc)


