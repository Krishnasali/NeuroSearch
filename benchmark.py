"""Tiny relevance benchmark for regression testing."""
import numpy as np
from engine import SAMPLE, CONFIG, retrieve

CASES = [('forecast store sales',{0,1,2}),('courier delivery stops',{9,10,11}),
         ('search ranking',{3,4,5}),('equipment failures',{6,7,8})]


def evaluate(mode):
    recalls, reciprocals=[],[]
    for query, relevant in CASES:
        order = np.argsort(-retrieve(SAMPLE,query,mode))
        recalls.append(len(relevant.intersection(order[:3]))/len(relevant))
        reciprocals.append(1/next(i for i,j in enumerate(order,1) if j in relevant))
    return float(np.mean(recalls)),float(np.mean(reciprocals))


if __name__=='__main__':
    for mode in CONFIG['modes'][:3]:
        recall, mrr = evaluate(mode)
        print(f'{mode}: Recall@3 {recall:.3f}, MRR {mrr:.3f}')
