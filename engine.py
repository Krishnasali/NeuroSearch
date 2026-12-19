"""Search a small corpus with lexical, latent and dense retrieval."""
import io
import csv
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

CONFIG = dict(name='NeuroSearch', title='Retrieval lab', action='Search index',
              description='Compare word overlap and latent similarity on the same query.',
              modes=['Rank fusion','Lexical','Latent semantic','Transformer + FAISS'],
              accept='.csv', prompt='Search query', query='how to forecast store sales')
SAMPLE = [
    ('Retail forecasting','Use weekly store sales and holidays to forecast future demand.'),
    ('Inventory control','Plan stock levels using a demand forecast for each store.'),
    ('Retail trends','Sales across stores change with the season and local holidays.'),
    ('Document retrieval','Index reports by topic using dense embeddings and cosine distance.'),
    ('Ranking metrics','Evaluate a search engine with relevance labels and reciprocal rank.'),
    ('Semantic search','Combine lexical retrieval and dense representations for ranking.'),
    ('Anomaly detection','Identify equipment failures using sensor anomalies.'),
    ('Sensor maintenance','Model vibration drift and anomalies over time.'),
    ('Machine health','Unexpected equipment failures can interrupt production.'),
    ('Route planning','Reduce courier travel by combining nearby delivery stops.'),
    ('Fleet capacity','Assign delivery stops to vehicles with enough capacity.'),
    ('Courier scheduling','Plan routes that meet delivery windows.')]


def corpus(files):
    if not files:
        return SAMPLE
    rows = []
    for row in csv.DictReader(io.StringIO(files[0][1].decode('utf-8-sig'))):
        if not row.get('title') or not row.get('text') or len(rows)>=2500:
            raise ValueError('Use title,text columns with at most 2500 nonempty entries.')
        rows.append((row['title'],row['text'][:2000]))
    if len(rows)<3:
        raise ValueError('Use at least three documents.')
    return rows


def dense(texts,query):
    import faiss
    from sentence_transformers import SentenceTransformer
    encoder=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
    vectors=encoder.encode(texts+[query],normalize_embeddings=True)
    db=faiss.IndexFlatIP(vectors.shape[1])
    db.add(vectors[:-1])
    similarities,indices=db.search(vectors[-1:],len(texts))
    scores=np.zeros(len(texts))
    scores[indices[0]]=similarities[0]
    return scores


def retrieve(documents, query, mode):
    if not query.strip():
        raise ValueError('Enter a search phrase.')
    texts=[title+' '+body for title,body in documents]
    if mode=='Transformer + FAISS':
        return dense(texts,query)
    vectorizer=TfidfVectorizer(stop_words='english',sublinear_tf=True,max_features=15000)
    x=vectorizer.fit_transform(texts)
    q=vectorizer.transform([query])
    lex=(x @ q.T).toarray().ravel()
    if mode=='Lexical' or not q.nnz or x.shape[1]<2:
        return lex
    model=TruncatedSVD(n_components=min(64,len(texts)//2,x.shape[1]-1),random_state=25)
    latent=normalize(model.fit_transform(x)) @ normalize(model.transform(q))[0]
    if mode=='Latent semantic':
        return latent
    # Reciprocal rank fusion uses ranks, avoiding dependence on either score's scale.
    fused=np.zeros(len(texts))
    for scores in [lex,latent]:
        for rank,i in enumerate(np.argsort(-scores),1):
            if scores[i]>1e-8:
                fused[i]+=1/(60+rank)
    return fused


def analyze(files,query,mode):
    documents=corpus(files)
    scores=retrieve(documents,query,mode)
    rows=[[documents[i][0],round(float(scores[i]),5),documents[i][1]]
          for i in np.argsort(-scores)[:15] if scores[i]>1e-8]
    return dict(heading=mode,metrics={'Indexed':len(scores),'Shown':len(rows),'Top score':rows[0][1] if rows else '—'},
                columns=['Title','Score','Passage'],rows=rows,chart=[r[:2] for r in rows],
                summary='Top result · '+rows[0][0] if rows else 'No positive match. Try different terms.',
                note='Scores compare documents within a mode. Fusion scores use reciprocal rank units.')
