"""Повторная разметка уникальных вопросов. Готовые результаты лежат в data/."""
import gzip
import json
import re
import pandas as pd


def annotate(doc):
    rows = []
    for word in doc:
        if word.is_space:
            continue
        rows.append([word.text, word.lemma_.lower(), word.pos_, word.tag_,
                     word.dep_, word.head.lemma_.lower(), word.head.pos_, word.is_sent_start])
    return rows


def build():
    import spacy
    nlp = spacy.load('en_core_web_sm', disable=['ner'])
    posts = pd.read_csv('data/pairs.csv.gz').drop_duplicates('qid')
    texts = (re.sub(r'https?://\S+', ' ', t).replace('’', "'") for t in posts.text)
    docs = nlp.pipe(texts, batch_size=40)
    with gzip.open('data/morph.jsonl.gz','wt',encoding='utf8') as out:
        for i,(qid,doc) in enumerate(zip(posts.qid,docs,strict=True)):
            out.write(json.dumps([qid,annotate(doc)],ensure_ascii=False)+'\n')
            if i%1000==0:
                print(i,flush=True)


if __name__=='__main__':
    build()
