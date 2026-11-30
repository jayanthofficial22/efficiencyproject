import pandas as pd, numpy as np, joblib, json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import shap

df = pd.read_csv('Thales_Group_Manufacturing.csv')
df['Datetime'] = pd.to_datetime(df['Date']+' '+df['Timestamp'], format='%d-%m-%Y %H:%M:%S')
df = df.sort_values('Datetime').reset_index(drop=True)
df = df.rename(columns={'Packet_Loss_%':'Packet_Loss','Quality_Control_Defect_Rate_%':'Defect_Rate',
                        'Production_Speed_units_per_hr':'Speed','Error_Rate_%':'Error_Rate',
                        'Predictive_Maintenance_Score':'PM_Score','Power_Consumption_kW':'Power',
                        'Temperature_C':'Temp','Vibration_Hz':'Vibration','Network_Latency_ms':'Latency'})
# feature engineering
df['Energy_per_Unit'] = df.Power/(df.Speed+1)
df['Error_to_Output'] = df.Error_Rate/(df.Speed+1)
df['Defect_to_Output'] = df.Defect_Rate/(df.Speed+1)
df['Network_Reliability'] = 1-(0.5*df.Latency/50+0.5*df.Packet_Loss/5)
df['Thermal_Vib_Stress'] = df.Temp*df.Vibration
g = df.groupby('Machine_ID')
df['Temp_Stability'] = g.Temp.transform(lambda s: s.rolling(10,min_periods=2).std()).fillna(0)
df['Vib_Stability'] = g.Vibration.transform(lambda s: s.rolling(10,min_periods=2).std()).fillna(0)
df = pd.concat([df, pd.get_dummies(df.Operation_Mode, prefix='Mode').astype(int)], axis=1)

feats = ['Temp','Vibration','Power','Latency','Packet_Loss','Defect_Rate','Speed','PM_Score','Error_Rate',
         'Energy_per_Unit','Error_to_Output','Defect_to_Output','Network_Reliability','Thermal_Vib_Stress',
         'Temp_Stability','Vib_Stability','Mode_Active','Mode_Idle','Mode_Maintenance']
classes = ['Low','Medium','High']; cmap = {c:i for i,c in enumerate(classes)}
y = df.Efficiency_Status.map(cmap)
# chronological split: first 80% train, last 20% test
cut = int(len(df)*0.8)
Xtr, Xte, ytr, yte = df[feats][:cut], df[feats][cut:], y[:cut], y[cut:]
sw = compute_sample_weight('balanced', ytr)

models = {
 'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
 'Random Forest': RandomForestClassifier(300, class_weight='balanced', n_jobs=-1, random_state=42, min_samples_leaf=3),
 'XGBoost': XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, n_jobs=-1, random_state=42, eval_metric='mlogloss'),
}
res = {}
for n,m in models.items():
    if n=='XGBoost': m.fit(Xtr,ytr,sample_weight=sw)
    else: m.fit(Xtr,ytr)
    p = m.predict(Xte)
    res[n] = dict(accuracy=accuracy_score(yte,p), macro_f1=f1_score(yte,p,average='macro'),
                  f1_per_class=dict(zip(classes,f1_score(yte,p,average=None).round(4))),
                  confusion=confusion_matrix(yte,p).tolist())
    print(n, {k:v for k,v in res[n].items() if k!='confusion'})
# stability: 5 random-seed CV-ish check on macro F1 (stratified resplits of train+test)
from sklearn.model_selection import StratifiedKFold, cross_val_score
for n in ['Logistic Regression','Random Forest']:
    s = cross_val_score(models[n], df[feats], y, cv=StratifiedKFold(5,shuffle=True,random_state=1), scoring='f1_macro', n_jobs=1)
    res[n]['cv_macro_f1_mean']=float(s.mean()); res[n]['cv_macro_f1_std']=float(s.std())
    print(n,'CV',s.mean().round(4),s.std().round(4))
# leakage check
dt = DecisionTreeClassifier(max_depth=4, class_weight='balanced', random_state=0).fit(Xtr[['Speed','Error_Rate']],ytr)
res['leak_check_tree_speed_error_only'] = dict(accuracy=accuracy_score(yte,dt.predict(Xte[['Speed','Error_Rate']])),
    macro_f1=f1_score(yte,dt.predict(Xte[['Speed','Error_Rate']]),average='macro'))
print('Speed+Error only tree', res['leak_check_tree_speed_error_only'])
# best model by macro F1
best = max(['Logistic Regression','Random Forest','XGBoost'], key=lambda k:res[k]['macro_f1']); print('best',best)
bm = models[best]
# explainability
exp = shap.TreeExplainer(models['XGBoost'])
samp = Xte.sample(2000, random_state=0)
sv = exp.shap_values(samp)
sv = np.array(sv) if isinstance(sv,list) else np.transpose(sv,(2,0,1))  # (class,n,feat)
imp = pd.DataFrame(np.abs(sv).mean(1).T, index=feats, columns=classes); imp['Overall']=imp.mean(1)
imp.sort_values('Overall',ascending=False).to_csv('shap_importance.csv')
print(imp.sort_values('Overall',ascending=False).head(8).round(3))
# save predictions for dashboard
xgb = models['XGBoost']; P = xgb.predict_proba(df[feats])
df['Pred'] = [classes[i] for i in P.argmax(1)]; df['Confidence'] = P.max(1)
for i,c in enumerate(classes): df['P_'+c]=P[:,i]
df.to_parquet('scored.parquet') if False else df.to_csv('scored.csv', index=False)
joblib.dump(dict(model=xgb, feats=feats, classes=classes), 'model.joblib')
json.dump(res, open('metrics.json','w'), indent=1, default=float)
