"""Тестування компонента: 12 прикладів + метрики на тестовій вибірці. Запуск з кореня: python src/evaluate.py"""
import json, sys, os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from fraud_component import *

d = make_dataset(); d.to_csv("data/orders_synthetic.csv", index=False)
Xtr, Xte, ytr, yte = train_test_split(d[FEATURES], d.is_fraud, test_size=0.3, stratify=d.is_fraud, random_state=1)
model = train(pd.concat([Xtr, ytr], axis=1))
p = model.predict_proba(Xte)[:, 1]
dec = [decide(model, r)[1] for _, r in Xte.iterrows()]
flag = np.array([x != "approve" for x in dec]).astype(int)
tn, fp, fn, tp = confusion_matrix(yte, flag).ravel()
M = dict(records=len(d), fraud=int(d.is_fraud.sum()), train=len(Xtr), test=len(Xte), test_fraud=int(yte.sum()),
         TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn),
         recall=round(recall_score(yte, flag), 3), precision=round(precision_score(yte, flag), 3),
         f1=round(f1_score(yte, flag), 3), auc=round(roc_auc_score(yte, p), 3),
         review_load=round(flag.mean(), 3), fraud_in_approved=round(yte[flag == 0].mean(), 3),
         zones={z: int(dec.count(z)) for z in set(dec)})
json.dump(M, open("results/metrics.json", "w"), ensure_ascii=False, indent=1); print(M)
pd.DataFrame([dict(threshold=t, recall=round(recall_score(yte, p >= t), 3), flagged=round((p >= t).mean(), 3))
              for t in [.05, .1, .15, .2, .3, .5]]).to_csv("results/threshold_sweep.csv", index=False)

base = dict(order_amount=200, amount_ratio=1.0, account_age_days=800, orders_24h=0, failed_payments=0,
            addr_mismatch=0, new_device=0, night_order=0)
def c(**k): b = dict(base); b.update(k); return b
cases = [
 (1, "Постійний клієнт, без аномалій", c(), "approve"),
 (2, "Акаунт 1 день, нова адреса й пристрій, нічне, сума x6", c(order_amount=1500, amount_ratio=6, account_age_days=1, orders_24h=3, failed_payments=2, addr_mismatch=1, new_device=1, night_order=1), "block_hold"),
 (3, "5 невдалих оплат, новий пристрій", c(order_amount=300, amount_ratio=1.2, account_age_days=400, orders_24h=1, failed_payments=5, new_device=1), "review_priority"),
 (4, "Лояльний клієнт, нова адреса доставки, сума x1.5", c(order_amount=270, amount_ratio=1.5, account_age_days=1200, addr_mismatch=1), "approve"),
 (5, "Акаунт 10 днів, нічне, 4 замовлення за добу, новий пристрій", c(order_amount=600, amount_ratio=3, account_age_days=10, orders_24h=4, failed_payments=1, new_device=1, night_order=1), "review_priority"),
 (6, "Дороге замовлення (x5) постійного клієнта, усе звично", c(order_amount=900, amount_ratio=5, account_age_days=1400), "approve"),
 (7, "Новий клієнт (0 днів), перше замовлення, нічне", c(account_age_days=0, night_order=1), "review"),
 (8, "3 невдалі оплати, знайомі пристрій і адреса", c(failed_payments=3, account_age_days=600), "review"),
 (9, "Аномальна сума x20, решта звична", c(order_amount=4000, amount_ratio=20, account_age_days=1000), "review"),
 (10, "6 замовлень за добу, знайомий пристрій", c(orders_24h=6, account_age_days=900), "review"),
 (11, "Некоректні дані: від'ємна сума, вік акаунта -5", c(order_amount=-50, amount_ratio=-0.25, account_age_days=-5), "reject_input"),
 (12, "Клієнт у подорожі (акаунт 3 роки): нова адреса, пристрій, нічне", c(account_age_days=1100, addr_mismatch=1, new_device=1, night_order=1), "approve")]
rows = []
for n, name, f, exp in cases:
    pr, got = decide(model, f)
    rows.append(dict(id=n, case=name, p=None if pr is None else round(pr, 2), expected=exp, got=got, ok="так" if got == exp else "ні"))
t = pd.DataFrame(rows); t.to_csv("results/test_cases.csv", index=False); print(t.to_string())
print("OK:", (t.ok == "так").sum(), "/", len(t))
