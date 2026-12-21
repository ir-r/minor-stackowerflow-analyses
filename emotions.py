"""Дополнительный опыт с GoEmotions. Вычисления выполняются локально."""
from pathlib import Path
from urllib.request import urlretrieve
import json
import numpy as np
import pandas as pd
import onnxruntime as ort
from tokenizers import Tokenizer

url = 'https://huggingface.co/SamLowe/roberta-base-go_emotions-onnx/resolve/main/'
root = Path('model')
root.mkdir(exist_ok=True)
for name in ['config.json','tokenizer.json','onnx/model_quantized.onnx']:
    path = root / Path(name).name
    if not path.exists():
        urlretrieve(url+name,path)

labels = json.loads((root/'config.json').read_text())['id2label']
tokenizer = Tokenizer.from_file(str(root/'tokenizer.json'))
tokenizer.enable_truncation(max_length=512)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 3
session = ort.InferenceSession(str(root/'model_quantized.onnx'),opts,providers=['CPUExecutionProvider'])

def predict(text):
    ids = np.array([tokenizer.encode(text).ids],dtype=np.int64)
    logits = session.run(None,dict(input_ids=ids,attention_mask=np.ones_like(ids)))[0][0]
    return {labels[str(i)]:float(p) for i,p in enumerate(1/(1+np.exp(-logits)))}

df = pd.read_csv('data/pairs.csv.gz')
df = df[df.group==10]
users = np.random.default_rng(42).choice(sorted(df.user.unique()),300,replace=False)
rows = []
for post in df[df.user.isin(users)].itertuples():
    rows.append(dict(qid=post.qid,**predict(post.text)))
    if len(rows)%100==0:
        print(len(rows),flush=True)
pd.DataFrame(rows).to_csv('data/emotions.csv',index=False)
