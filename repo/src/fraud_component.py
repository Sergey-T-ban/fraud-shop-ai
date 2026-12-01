"""AI-компонент «Виявлення шахрайських замовлень» (фінальна версія, ПР-8).
Гібрид: валідація входу + правила-тригери + логістична регресія + пороги рішень."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

FEATURES = ["order_amount", "amount_ratio", "account_age_days", "orders_24h",
            "failed_payments", "addr_mismatch", "new_device", "night_order"]
T_REVIEW, T_PRIORITY, T_BLOCK = 0.10, 0.50, 0.80   # пороги з ПР-7

def make_dataset(n=2000, seed=42):
    """Синтетичний набір замовлень (структура ознак із ПР-2)."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "order_amount": r.lognormal(5.0, 0.8, n).round(2),
        "account_age_days": r.integers(0, 1500, n),
        "orders_24h": r.poisson(0.6, n),
        "failed_payments": r.poisson(0.3, n),
        "addr_mismatch": r.binomial(1, 0.12, n),
        "new_device": r.binomial(1, 0.20, n),
        "night_order": r.binomial(1, 0.15, n)})
    avg = r.lognormal(5.0, 0.4, n)
    d["amount_ratio"] = (d.order_amount / avg).round(2)
    z = (-3.7 + 0.55*np.log1p(d.amount_ratio*3) + 0.9*d.addr_mismatch + 1.1*d.new_device
         + 0.7*d.night_order + 0.55*d.failed_payments + 0.45*d.orders_24h
         - 0.0012*d.account_age_days + r.normal(0, 0.6, n))
    d["is_fraud"] = (r.random(n) < 1/(1+np.exp(-z))).astype(int)
    return d

def train(d):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return m.fit(d[FEATURES], d.is_fraud)

def is_valid(row):
    nonneg = ["order_amount", "amount_ratio", "account_age_days", "orders_24h", "failed_payments"]
    return bool(not pd.Series(row)[FEATURES].isna().any() and all(row[k] >= 0 for k in nonneg))

def has_trigger(row):
    return bool((row["failed_payments"] >= 4 and row["new_device"] == 1)
                or row["amount_ratio"] >= 10 or row["orders_24h"] >= 5)

def decide(model, row):
    """Повертає (p, рішення). Рішення: approve | review | review_priority | block_hold | reject_input."""
    row = pd.Series(row)
    if not is_valid(row):
        return None, "reject_input"          # результат ШІ не використовується
    p = float(model.predict_proba(pd.DataFrame([row[FEATURES]]))[0, 1])
    if p >= T_BLOCK: return p, "block_hold"
    if p >= T_PRIORITY: return p, "review_priority"
    if p >= T_REVIEW or has_trigger(row): return p, "review"
    return p, "approve"
