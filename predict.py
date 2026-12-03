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
}

frames = {}
for name, t in tickers.items():
    try:
        frames[name] = yf.download(t, start='2015-01-01', progress=False)['Close'].squeeze()
    except Exception as e:
        print('Skipped', name, e)
df = pd.concat(frames, axis=1).ffill().dropna(subset=['gold', 'usdinr'])
df = df.dropna(thresh=int(df.shape[1] * 0.7))


def make_features(df):
    f = pd.DataFrame(index=df.index)
    for c in df.columns:
        f[c + '_ret1'] = df[c].pct_change(1)
        f[c + '_ret5'] = df[c].pct_change(5)
    f['gold_ma10_gap'] = df['gold'] / df['gold'].rolling(10).mean() - 1
    f['gold_ma50_gap'] = df['gold'] / df['gold'].rolling(50).mean() - 1
    f['gold_ma200_gap'] = df['gold'] / df['gold'].rolling(200).mean() - 1
    delta = df['gold'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f['gold_rsi'] = 100 - 100 / (1 + gain / loss)
    f['gold_vol10'] = df['gold'].pct_change().rolling(10).std()
    f['gold_silver_ratio'] = df['gold'] / df['silver']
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

data = f.copy()
data['target'] = (india.shift(-1) > india).astype(int)
live = f.iloc[[-1]].fillna(0)
data = data.replace([np.inf, -np.inf], np.nan).dropna()
X, y = data.drop(columns='target'), data['target']

models = {
    'Logistic': make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
    'RandomForest': RandomForestClassifier(n_estimators=400, max_depth=3, min_samples_leaf=30, random_state=1),
    'GradBoost': GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=1),
}

calls = {}
for name, m in models.items():
    m.fit(X, y)
    calls[name] = round(float(m.predict_proba(live)[0][1]), 3)

avg_up = round(sum(calls.values()) / len(calls), 3)
verdict = 'UP' if avg_up >= 0.5 else 'DOWN'

record = {
    'run_time_ist': now.strftime('%Y-%m-%d %H:%M'),
    'latest_data_date': data_date,
    'latest_proxy_price': round(float(india.iloc[-1]), 2),
    'prob_up': calls,
    'average_prob_up': avg_up,
    'verdict': verdict,
}
print(json.dumps(record, indent=2))

# Append to the log file
log_path = 'predictions.csv'
row = pd.DataFrame([{
    'run_time_ist': record['run_time_ist'],
    'latest_data_date': data_date,
    'proxy_price': record['latest_proxy_price'],
    'logistic': calls['Logistic'],
    'forest': calls['RandomForest'],
    'boost': calls['GradBoost'],
    'avg_prob_up': avg_up,
    'verdict': verdict,
    'actual_next_day': '',
}])
if os.path.exists(log_path):
    old = pd.read_csv(log_path, dtype=str)
    # Fill in yesterday's actual result using the new price
    if len(old) > 0 and old.iloc[-1]['actual_next_day'] in ('', 'nan'):
        prev_price = float(old.iloc[-1]['proxy_price'])
        if old.iloc[-1]['latest_data_date'] != data_date:
            old.loc[old.index[-1], 'actual_next_day'] = 'UP' if record['latest_proxy_price'] > prev_price else 'DOWN'
    out = pd.concat([old, row.astype(str)], ignore_index=True)
else:
    out = row.astype(str)
out.to_csv(log_path, index=False)

# Scorecard
done = out[out['actual_next_day'].isin(['UP', 'DOWN'])]
if len(done) > 0:
    hit = (done['verdict'] == done['actual_next_day']).mean()
    print(f'Scorecard: {len(done)} days checked, correct {hit:.1%}')
