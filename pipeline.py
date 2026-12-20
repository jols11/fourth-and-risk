"""Run from the repository root. Raw files stay local."""
from pathlib import Path
import hashlib
import json

import duckdb
import numpy as np
import pandas as pd
import requests
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

YEARS = range(2021, 2026)
FEATURES = ['yardline_100', 'ydstogo', 'game_seconds_remaining', 'score_differential']
FIELDS = FEATURES + 'season game_id play_id posteam defteam qtr down timeout penalty qb_kneel qb_spike play_type'.split()
DATA = Path('data')
OUT = Path('results')


def load(year):
    path = DATA / f'{year}.parquet'
    if not path.exists():
        url = f'https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.parquet'
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        temp = path.with_suffix('.partial')
        temp.write_bytes(response.content)
        pd.read_parquet(temp, columns=FIELDS)
        temp.replace(path)
    frame = pd.read_parquet(path, columns=FIELDS)
    if frame.empty or frame.season.isna().any() or not frame.season.eq(year).all():
        raise ValueError(f'Unexpected season in {path}')
    return frame, hashlib.sha256(path.read_bytes()).hexdigest()


def curate(db, frame):
    ids = frame[['game_id', 'play_id']]
    if ids.isna().any().any() or ids.duplicated().any():
        raise ValueError('Missing or duplicate play identifiers')
    db.register('raw', frame)
    db.execute(Path('sql/decisions.sql').read_text())
    return db.sql('SELECT * FROM decisions ORDER BY season, game_id, play_id').df()


def split(frame):
    return {name: frame[frame.season.isin(years)] for name, years in
            [('train', range(2021, 2024)), ('validation', [2024]), ('test', [2025])]}


def train(frame):
    models = dict(frequency=DummyClassifier(strategy='prior'),
                  logistic=make_pipeline(StandardScaler(), LogisticRegression()),
                  boosted=HistGradientBoostingClassifier(max_leaf_nodes=15, max_iter=100,
                                                         early_stopping=False, random_state=11))
    return {key: estimator.fit(frame[FEATURES], frame.go) for key, estimator in models.items()}


def evaluate(frame, models, name):
    scores, bins = [], []
    for key, model in models.items():
        p = model.predict_proba(frame[FEATURES])[:, 1]
        y = frame.go
        scores.append(dict(split=name, model=key, n=len(y), actual=y.mean(), predicted=p.mean(),
                           auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                           brier=brier_score_loss(y, p)))
        for band in range(10):
            mask = np.minimum((p * 10).astype(int), 9) == band
            if mask.any():
                bins.append(dict(split=name, model=key, band=band, n=mask.sum(),
                                 predicted=p[mask].mean(), actual=y[mask].mean()))
    return scores, bins


def by_team(frame, repetitions=2000):
    """Percentile intervals resample games within team with replacement."""
    rng = np.random.default_rng(11)
    rows = []
    for team, subset in frame.groupby('posteam'):
        if len(subset) < 30 or subset.game_id.nunique() < 10:
            continue
        games = subset.groupby('game_id').agg(actual=('go', 'sum'), expected=('expected', 'sum'),
                                             n=('go', 'size'))
        picks = rng.integers(len(games), size=(repetitions, len(games)))
        totals = games.to_numpy()[picks].sum(axis=1)
        lo, hi = np.quantile((totals[:, 0] - totals[:, 1]) / totals[:, 2], [.025, .975])
        rows.append(dict(team=team, n=len(subset), games=len(games), actual=subset.go.mean(),
                         expected=subset.expected.mean(), gap=(subset.go-subset.expected).mean(),
                         lower=lo, upper=hi))
    return pd.DataFrame(rows)


def save(table, name):
    table.to_csv(OUT / f'{name}.csv', index=False, float_format='%.8f')


def main():
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    frames, metadata = [], {}
    for year in YEARS:
        df, digest = load(year)
        frames.append(df)
        metadata[year] = dict(rows=len(df), sha256=digest, missing=df.isna().sum().to_dict(),
                              duplicates=int(df.duplicated(['game_id', 'play_id']).sum()))
    (OUT / 'source.json').write_text(json.dumps(metadata, indent=2))
    with duckdb.connect() as db:
        df = curate(db, pd.concat(frames, ignore_index=True))
        save(db.sql('SELECT stage, count(*) AS n FROM audited GROUP BY stage ORDER BY stage').df(), 'audit')
        for query in ['summary', 'context']:
            save(db.sql(Path(f'sql/{query}.sql').read_text()).df(), query)
    groups = split(df)
    save(pd.DataFrame([dict(split=k, n=len(v), rate=v.go.mean()) for k, v in groups.items()]), 'splits')
    models = train(groups['train'])
    save(pd.DataFrame(dict(feature=FEATURES, standardized_log_odds=models['logistic'][-1].coef_[0])), 'coefficients')
    scores, bins = [], []
    df['expected'] = np.nan
    for name in ['validation', 'test']:
        subset = groups[name]
        measures, calibration = evaluate(subset, models, name)
        scores.extend(measures)
        bins.extend(calibration)
        p = models['boosted'].predict_proba(subset[FEATURES])[:, 1]
        df.loc[subset.index, 'expected'] = p
        save(by_team(subset.assign(expected=p)), name)
    save(pd.DataFrame(scores), 'metrics')
    save(pd.DataFrame(bins), 'calibration')
    df.to_parquet(DATA / 'decisions.parquet', index=False)
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == '__main__':
    main()
