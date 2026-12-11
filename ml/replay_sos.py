"""Replay the earlier 50-wearer synthetic test (seed 490) on both matchers."""
from datetime import datetime
import json
import numpy as np
from threadpoolctl import threadpool_limits
from ml.synthetic_wearable import simulate_session, SCENARIOS
from ml.adaptive_sos import fit_adaptive, mark_example, validate_combination, similarity, ADAPTIVE_MATCH
from ml.signal_threshold import score_windows
from ml.sos_matcher import apply_matcher, load_matcher
from ml.train_sos_matcher import BASE
from ml.evaluate_sos_matcher import summarize


def replay():
    rng = np.random.default_rng(490)
    model = load_matcher()
    old, new = [], []
    for person in range(50):
        marks, validation, test = [], [], []
        for day in range(5):
            for scene in rng.permutation(list(SCENARIOS)*3):
                rows = list(simulate_session('device_2',rng,str(person),'test',str(scene)))
                press = next((i for i,r in enumerate(rows) if r['button_pressed']),None)
                marked = press is not None
                end = press if marked else len(rows)//2
                win = rows[max(0,end-50):end]
                x = mark_example(win,datetime.fromisoformat(rows[end]['ts']))
                if day<4 and marked:
                    marks.append((day,x))
                if day==3 and x is not None:
                    validation.append((marked,x,score_windows(win,BASE)[-1]['status']=='above'))
                if day==4:
                    test.append((marked,x,rows[max(0,end-52):end]))
        fit = fit_adaptive([(d,x) for d,x in marks[-30:] if x is not None])
        enabled = False
        if fit:
            prototype = fit['prototype']
            enabled = validate_combination(prototype,
                [(x,b) for y,x,b in validation if y],
                [(x,b) for y,x,b in validation if not y])['enabled']
        for marked,x,rows in test:
            if x is None:
                old.append((marked,None))
                new.append((marked,None))
                continue
            assessments = score_windows(rows,BASE)
            if enabled and similarity(x,prototype)>=ADAPTIVE_MATCH:
                assessments[-1].update(status='above',flag_source='adaptive')
            old.append((marked,assessments[-1]['status']=='above'))
            apply_matcher(rows,assessments,model)
            new.append((marked,assessments[-1]['status']=='above'))
    return dict(synthetic_only=True,original=summarize(old),updated=summarize(new))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(replay(),indent=2))
