
# Paste into pipeline.py right AFTER the model-training loop (the `for n,m in models.items()` block)
# and BEFORE the "# stability" / "# leakage check" sections.
# Needs: df, feats, classes, y, cut, ytr, yte, sw, models (all already defined above that point).
from sklearn.base import clone
from sklearn.tree import export_text

# 1) Verify the labelling rule directly against the raw data (no model involved)
rule = np.where((df.Speed > 400) & (df.Error_Rate < 2), 'High',
        np.where((df.Speed > 200) & (df.Error_Rate < 5), 'Medium', 'Low'))
rule_acc = float((rule == df.Efficiency_Status).mean())
print('Rule-only accuracy on full data:', round(rule_acc, 6))

# 2) Retrain every model WITHOUT any feature derived from Speed or Error_Rate
leak = ['Speed', 'Error_Rate', 'Error_to_Output', 'Defect_to_Output', 'Energy_per_Unit']
feats_clean = [f for f in feats if f not in leak]
Xtr_c, Xte_c = df[feats_clean][:cut], df[feats_clean][cut:]

base_acc = float((yte == ytr.mode()[0]).mean())
print('Majority-class baseline accuracy (test):', round(base_acc, 4))

for n, m in models.items():
    mc = clone(m)
    if n == 'XGBoost':
        mc.fit(Xtr_c, ytr, sample_weight=sw)
    else:
        mc.fit(Xtr_c, ytr)
    p = mc.predict(Xte_c)
    key = n + ' (no leak)'
    res[key] = dict(
        accuracy=accuracy_score(yte, p),
        macro_f1=f1_score(yte, p, average='macro', zero_division=0),
        f1_per_class=dict(zip(classes, f1_score(yte, p, average=None, zero_division=0).round(4))),
        confusion=confusion_matrix(yte, p).tolist())
    print(key, {k: v for k, v in res[key].items() if k != 'confusion'})

res['rule_check'] = dict(rule_accuracy=rule_acc, majority_baseline_accuracy=base_acc)

# 3) Exact thresholds recovered by a shallow tree (for the write-up)
dt_rules = DecisionTreeClassifier(max_depth=4, class_weight='balanced', random_state=0).fit(Xtr[['Speed', 'Error_Rate']], ytr)
print(export_text(dt_rules, feature_names=['Speed', 'Error_Rate']))

# 4) Before/after table
print('\nBefore vs after removing leaking features (test macro-F1):')
for n in models:
    print(f"  {n:22s} full={res[n]['macro_f1']:.4f}   no-leak={res[n + ' (no leak)']['macro_f1']:.4f}")
# ===== END NO-LEAK EXPERIMENT =====