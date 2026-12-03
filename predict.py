import os
import json
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone, timedelta
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings('ignore')

tickers = {
    'gold': 'GC=F', 'silver': 'SI=F', 'usdinr': 'INR=X', 'dxy': 'DX-Y.NYB',
    'tnx': '^TNX', 'us2y': '^IRX', 'vix': '^VIX', 'oil': 'CL=F',
    'spx': '^GSPC', 'nifty': '^NSEI', 'goldbees': 'GOLDBEES.NS',
    'copper': 'HG=F', 'gdx': 'GDX',
}

frames = {}
for name, t in tickers.items():
    try:
        frames[name] = yf.download(t, start='2010-01-01', progress=False)['Close'].squeeze()
    except Exception as e:
        print('Skipped', name, e)
df = pd.concat(frames, axis=1).ffill().dropna(subset=['gold', 'usdinr'])
df = df.dropna(thresh=int(df.shape[1] * 0.6))


def make_features(df):
    f = pd.DataFrame(index=df.index)
    for c in df.columns:
        f[c + '_ret1'] = df[c].pct_change(1)
        f[c + '_ret5'] = df[c].pct_change(5)
        f[c + '_ret20'] = df[c].pct_change(20)
    for w in (10, 50, 200):
        f[f'gold_ma{w}_gap'] = df['gold'] / df['gold'].rolling(w).mean() - 1
    delta = df['gold'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f['gold_rsi'] = 100 - 100 / (1 + gain / loss)
    gret = df['gold'].pct_change()
    f['gold_vol10'] = gret.rolling(10).std()
    f['gold_vol60'] = gret.rolling(60).std()
    f['vol_regime'] = f['gold_vol10'] / f['gold_vol60']
    f['gold_silver_ratio'] = df['gold'] / df['silver']
    f['gold_vs_dxy_5d'] = df['gold'].pct_change(5) - df['dxy'].pct_change(5)
    f['gold_vs_yield_5d'] = df['gold'].pct_change(5) + df['tnx'].diff(5) / 100
    f['rupee_trend_20'] = df['usdinr'] / df['usdinr'].rolling(20).mean() - 1
    f['india_gold_vs_comex_5d'] = (
        (df['goldbees'].pct_change(5) - df['gold'].pct_change(5)) if 'goldbees' in df else 0
    )
    india = df['gold'] * df['usdinr']
    f['india_ret1'] = india.pct_change(1)
    idx = df.index
    f['us_jobs_day'] = ((idx.weekday == 4) & (idx.day <= 7)).astype(int)
    f['month_end'] = idx.is_month_end.astype(int)
    f['festival_season'] = idx.month.isin([9, 10, 11]).astype(int)
    f['wedding_season'] = idx.month.isin([11, 12, 1, 2, 4, 5]).astype(int)
    f['day_of_week'] = idx.weekday
    return f, india


f, india = make_features(df)

IST = timezone(timedelta(hours=5, minutes=30))
now = datetime.now(IST)
data_date = str(df.index[-1].date())
live = f.iloc[[-1]].replace([np.inf, -np.inf], np.nan).fillna(0)


def new_models():
    return {
        'Logistic': make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
        'RandomForest': RandomForestClassifier(n_estimators=400, max_depth=3, min_samples_leaf=30, random_state=1),
        'GradBoost': GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=1),
    }


results = {}
for label, horizon in [('tomorrow', 1), ('next_week', 5), ('next_month', 21)]:
    data = f.copy()
    data['target'] = (india.shift(-horizon) > india).astype(int)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    X, y = data.drop(columns='target'), data['target']
    probs = {}
    for name, m in new_models().items():
        m.fit(X, y)
        probs[name] = round(float(m.predict_proba(live)[0][1]), 3)
    avg = round(sum(probs.values()) / len(probs), 3)
    ups = sum(p >= 0.5 for p in probs.values())
    agree = ups == 3 or ups == 0
    confident = avg >= 0.58 or avg <= 0.42
    if agree and confident:
        verdict = 'UP' if avg >= 0.5 else 'DOWN'
    else:
        verdict = 'NO CLEAR CALL'
    results[label] = {'probs': probs, 'avg_prob_up': avg, 'verdict': verdict}

record = {
    'run_time_ist': now.strftime('%Y-%m-%d %H:%M'),
    'latest_data_date': data_date,
    'latest_proxy_price': round(float(india.iloc[-1]), 2),
    'results': results,
}
print(json.dumps(record, indent=2))

# ---- Log file with automatic scorecard ----
log_path = 'predictions.csv'
cols = ['run_time_ist', 'latest_data_date', 'proxy_price',
        'logistic', 'forest', 'boost', 'avg_prob_up', 'verdict',
        'week_verdict', 'month_verdict', 'actual_next_day']
t = results['tomorrow']
row = {
    'run_time_ist': record['run_time_ist'],
    'latest_data_date': data_date,
    'proxy_price': record['latest_proxy_price'],
    'logistic': t['probs']['Logistic'],
    'forest': t['probs']['RandomForest'],
    'boost': t['probs']['GradBoost'],
    'avg_prob_up': t['avg_prob_up'],
    'verdict': t['verdict'],
    'week_verdict': results['next_week']['verdict'],
    'month_verdict': results['next_month']['verdict'],
    'actual_next_day': '',
}

if os.path.exists(log_path):
    old = pd.read_csv(log_path, dtype=str)
    for c in cols:
        if c not in old.columns:
            old[c] = ''
    old = old[cols].fillna('')
    if len(old) > 0 and old.iloc[-1]['actual_next_day'] in ('', 'nan'):
        if old.iloc[-1]['latest_data_date'] != data_date:
            prev = float(old.iloc[-1]['proxy_price'])
            old.loc[old.index[-1], 'actual_next_day'] = 'UP' if record['latest_proxy_price'] > prev else 'DOWN'
    out = pd.concat([old, pd.DataFrame([row]).astype(str)], ignore_index=True)
else:
    out = pd.DataFrame([row]).astype(str)[cols]
out.to_csv(log_path, index=False)

# ---- Scorecard ----
done = out[out['actual_next_day'].isin(['UP', 'DOWN'])]
if len(done) > 0:
    called = done[done['verdict'].isin(['UP', 'DOWN'])]
    print(f'Days checked: {len(done)} | days with a clear call: {len(called)}')
    if len(called) > 0:
        hit = (called['verdict'] == called['actual_next_day']).mean()
        print(f'Accuracy on clear calls: {hit:.1%}')
    base = (done['actual_next_day'] == 'UP').mean()
    print(f'For reference, UP happened on {base:.1%} of checked days')
