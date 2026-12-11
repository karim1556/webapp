"""Reproducible, synthetic-only evaluation. No cutoff tuning on test data."""
import json
from threadpoolctl import threadpool_limits
from ml.train_sos_matcher import BASE, cases, sessions
from ml.sos_matcher import apply_matcher, features, load_matcher
from ml.signal_threshold import score_windows


def summarize(pairs):
    tp = sum(y and flag is True for y,flag in pairs)
    fp = sum(not y and flag is True for y,flag in pairs)
    fn = sum(y and flag is False for y,flag in pairs)
    tn = sum(not y and flag is False for y,flag in pairs)
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,skipped=len(pairs)-tp-fp-fn-tn,
                skipped_sos=sum(y and flag is None for y,flag in pairs),
                accuracy=round((tp+tn)/(tp+tn+fp+fn),4),recall=round(tp/(tp+fn),4),
                recall_all=round(tp/sum(y for y,_ in pairs),4),
                precision=round(tp/max(1,tp+fp),4),false_positive_rate=round(fp/(fp+tn),4))


def snapshot(bundle, seed, midpoint=False):
    baseline, updated, batch = [], [], []
    for rows,marked in cases(seed,1600,'test',midpoint):
        assessment = score_windows(rows,BASE)[-1] if len(rows)==50 else {}
        state = assessment.get('status')
        flag = state=='above' if state in ('above','below') else None
        baseline.append((marked,flag))
        vector = features(rows) if flag is not None else None
        if vector is not None:
            batch.append((len(updated),vector))
        updated.append((marked,flag))
    for (i,_),prob in zip(batch,bundle['model'].predict_proba([x for _,x in batch])[:,1]):
        updated[i] = (updated[i][0],bool(prob>=bundle['cutoff']))
    return dict(pulse=summarize(baseline),multisensor=summarize(updated),multisensor_windows=len(batch))


def continuous(bundle, seed):
    # Count a hit only within 30 seconds before the first press.
    # Count any flag anywhere in an unmarked session as a false alarm.
    from datetime import datetime
    old,new=[],[]
    for rows,mark in sessions(seed,800,'test'):
        usable = rows[:mark] if mark is not None else rows
        items = score_windows(usable,BASE)
        first = 0
        if mark is not None:
            end = datetime.fromisoformat(rows[mark]['ts'])
            first = sum((end-datetime.fromisoformat(row['ts'])).total_seconds()>30 for row in usable)
        def outcome():
            states = [a['status'] for a in items[first:] if a['status'] in ('above','below')]
            return (mark is not None,'above' in states if states else None)
        old.append(outcome())
        apply_matcher(usable,items,bundle)
        new.append(outcome())
    return dict(pulse=summarize(old),multisensor=summarize(new))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        model = load_matcher()
        results = dict(synthetic_only=True,cutoff=model['cutoff'],matched=snapshot(model,4203),
                       midpoint=snapshot(model,4203,True),continuous=continuous(model,4204))
        print(json.dumps(results,indent=2))
