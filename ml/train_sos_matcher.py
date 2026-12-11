"""Train and test a research matcher against synthetic first-button events."""
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ml.signal_threshold import load_model, score_windows
from ml.sos_matcher import features, ARTIFACT, VERSION, FIELDS
from ml.synthetic_wearable import simulate_session, SCENARIOS

BASE = load_model('device_2')


def sessions(seed, count, split):
    rng = np.random.default_rng(seed)
    for i, scene in enumerate(rng.permutation(np.resize(SCENARIOS, count))):
        rows = list(simulate_session('device_2', rng, f'{seed}-{i}', split, str(scene)))
        mark = next((j for j,r in enumerate(rows) if r['button_pressed']),None)
        yield rows, mark


def cases(seed, count, split, midpoint=False):
    # Draw negative endpoints from the same distribution as positive ones.
    # Use a separate random stream so both comparisons replay identical sessions.
    samples = list(sessions(seed,count,split))
    offsets = [m for _,m in samples if m is not None]
    rng = np.random.default_rng(seed+10000)
    for rows,mark in samples:
        end = mark
        if end is None:
            end = len(rows)//2 if midpoint else int(rng.choice(offsets))
            while end >= len(rows):
                end = int(rng.choice(offsets))
        yield rows[max(0,end-50):end],mark is not None


def training(seed,count,split):
    items = [(features(r),y) for r,y in cases(seed,count,split)]
    return [(x,y) for x,y in items if x is not None]


def fit():
    x,y = zip(*training(3201,6000,'train'))
    clf = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=10,min_samples_leaf=30,
        l2_regularization=3,learning_rate=.07, random_state=3201,early_stopping=False).fit(x,y)
    cx,cy = zip(*training(3202,1600,'calibration'))
    prob = clf.predict_proba(cx)[:,1]
    cy = np.array(cy)
    def objective(t):
        recall = np.mean(prob[cy]>=t)
        fpr = np.mean(prob[~cy]>=t)
        return (fpr <= .15, recall-fpr, recall)
    cutoff = float(max(np.arange(10,91)/100,key=objective))
    print('Training, calibration, cutoff',len(y),len(cy),cutoff,flush=True)
    return dict(model=clf,cutoff=cutoff,version=VERSION,fields=FIELDS,sklearn=sklearn.__version__)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        joblib.dump(fit(),ARTIFACT,compress=3)
