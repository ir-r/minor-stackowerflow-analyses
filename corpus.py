"""Сбор пар из архива Questions.csv. Запуск из корня репозитория."""
import csv
import html
import io
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

URL = 'https://www.kaggle.com/api/v1/datasets/download/stackoverflow/pythonquestions/Questions.csv'
CODE = re.compile(r'<(pre|code)\b.*?</\1>', re.I | re.S)
TAG = re.compile('<[^>]+>')


def clean(body):
    plain = TAG.sub(' ', CODE.sub(' ', body))
    words = len(re.findall('[a-zA-Z]+', plain))
    text = ' '.join(html.unescape(plain).split())
    return words, text, bool(re.search(r'<pre\b', body, re.I))


def build(path):
    if not path.exists():
        urlretrieve(URL, path)
    authors = defaultdict(list)
    with zipfile.ZipFile(path) as z, z.open('Questions.csv') as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding='utf-8', errors='replace', newline=''))
        next(reader)
        for total, (qid, user, date, score, title, body) in enumerate(reader, 1):
            if user.isdigit():
                authors[int(user)].append((date, int(qid), title, body))

    rows = []
    counts = []
    for last in [10, 20]:
        enough = same_year = selected = 0
        for user, posts in authors.items():
            if len(posts) < last:
                continue
            enough += 1
            posts.sort()
            pair = [posts[0], posts[last - 1]]
            if pair[0][0][:4] != pair[1][0][:4]:
                continue
            same_year += 1
            cleaned = [clean(post[3]) for post in pair]
            if min(x[0] for x in cleaned) < 30:
                continue
            selected += 1
            for rank, post, values in zip([1,last], pair, cleaned):
                date, qid, title, _ = post
                length, text, block = values
                rows.append([last, user, rank, qid, date, title, text, block])
        counts.append([last, total, len(authors), enough, same_year, selected])
    Path('data').mkdir(exist_ok=True)
    cols = ['group','user','rank','qid','date','title','text','block']
    pd.DataFrame(rows, columns=cols).to_csv('data/pairs.csv.gz', index=False)
    sources = pd.DataFrame(rows, columns=cols)[['qid','user']].drop_duplicates()
    sources['post'] = 'https://stackoverflow.com/q/' + sources.qid.astype(str)
    sources['author'] = 'https://stackoverflow.com/users/' + sources.user.astype(str)
    sources.to_csv('data/sources.csv', index=False)
    cols = ['group','posts','users','enough','same_year','selected']
    pd.DataFrame(counts, columns=cols).to_csv('data/selection.csv', index=False)
    print(counts)


if __name__ == '__main__':
    build(Path(sys.argv[1] if len(sys.argv)>1 else 'questions.zip'))
