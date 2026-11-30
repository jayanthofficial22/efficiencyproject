import streamlit as st, pandas as pd, numpy as np, joblib, json, shap
import plotly.express as px, plotly.graph_objects as go

st.set_page_config(page_title="Smart Factory Efficiency", layout="wide")
COL = {'Low':'#d9534f','Medium':'#f0ad4e','High':'#5cb85c'}

@st.cache_data
def load():
    d = pd.read_csv('scored.csv', parse_dates=['Datetime'])
    return d, pd.read_csv('shap_importance.csv', index_col=0), json.load(open('metrics.json'))
@st.cache_resource
def get_model():
    m = joblib.load('model.joblib'); return m, shap.TreeExplainer(m['model'])
df, imp, metrics = load(); M, expl = get_model()
feats, classes, model = M['feats'], M['classes'], M['model']

def featurize(r):
    r = dict(r)
    r['Energy_per_Unit']=r['Power']/(r['Speed']+1); r['Error_to_Output']=r['Error_Rate']/(r['Speed']+1)
    r['Defect_to_Output']=r['Defect_Rate']/(r['Speed']+1)
    r['Network_Reliability']=1-(0.5*r['Latency']/50+0.5*r['Packet_Loss']/5)
    r['Thermal_Vib_Stress']=r['Temp']*r['Vibration']
    for m in ['Active','Idle','Maintenance']: r['Mode_'+m]=int(r['Operation_Mode']==m)
    return pd.DataFrame([r])[feats]

# ---- sidebar filters
st.sidebar.title("Filters")
machines = st.sidebar.multiselect("Machines", sorted(df.Machine_ID.unique()), default=[])
modes = st.sidebar.multiselect("Operation mode", ['Active','Idle','Maintenance'], default=['Active','Idle','Maintenance'])
dmin, dmax = df.Datetime.min().date(), df.Datetime.max().date()
win = st.sidebar.date_input("Time window", (dmin, dmax), min_value=dmin, max_value=dmax)
netq = st.sidebar.slider("Min network reliability", 0.0, 1.0, 0.0, 0.05)
f = df[df.Operation_Mode.isin(modes) & (df.Network_Reliability>=netq)]
if machines: f = f[f.Machine_ID.isin(machines)]
if len(win)==2: f = f[(f.Datetime.dt.date>=win[0])&(f.Datetime.dt.date<=win[1])]
st.sidebar.caption(f"{len(f):,} readings selected")
if f.empty: st.warning("No data for these filters."); st.stop()

st.title("AI-Based Manufacturing Efficiency Classification")
t1,t2,t3,t4,t5 = st.tabs(["Prediction","Machine insights","Explainability","Operational monitoring","Model report"])

# ---- 1 Prediction with what-if sliders
with t1:
    c1,c2 = st.columns([1,1])
    with c1:
        st.subheader("Live reading / what-if")
        base = f.iloc[-1]
        st.caption(f"Defaults = latest filtered reading (Machine {int(base.Machine_ID)}, {base.Datetime}). Move sliders to test sensitivity.")
        v = {}
        v['Operation_Mode'] = st.selectbox("Operation mode", ['Active','Idle','Maintenance'], index=['Active','Idle','Maintenance'].index(base.Operation_Mode))
        rng = {'Speed':(0.,500.),'Error_Rate':(0.,15.),'Defect_Rate':(0.,10.),'Temp':(0.,90.),'Vibration':(0.,5.),
               'Power':(0.,10.),'Latency':(0.,50.),'Packet_Loss':(0.,5.),'PM_Score':(0.,1.)}
        for k,(lo,hi) in rng.items(): v[k]=st.slider(k.replace('_',' '),lo,hi,float(np.clip(base[k],lo,hi)))
        for k in ['Temp_Stability','Vib_Stability']: v[k]=float(base[k])
    X = featurize(v); p = model.predict_proba(X)[0]; lab = classes[int(p.argmax())]
    with c2:
        st.subheader("Predicted efficiency")
        st.markdown(f"<h1 style='color:{COL[lab]}'>{lab}</h1>", unsafe_allow_html=True)
        g = go.Figure(go.Indicator(mode="gauge+number", value=p.max()*100, number={'suffix':'%'},
            title={'text':"Prediction confidence"}, gauge={'axis':{'range':[0,100]},'bar':{'color':COL[lab]}}))
        g.update_layout(height=260, margin=dict(t=50,b=0)); st.plotly_chart(g, width='stretch')
        st.plotly_chart(px.bar(x=classes,y=p,color=classes,color_discrete_map=COL,labels={'x':'','y':'Probability'},height=220), width='stretch')
    sv = expl.shap_values(X); sv = np.array(sv)[int(p.argmax()),0] if isinstance(sv,list) else sv[0,:,int(p.argmax())]
    s = pd.Series(sv,index=feats).sort_values(key=abs,ascending=False).head(8)[::-1]
    st.subheader(f"Why '{lab}'? Top feature contributions")
    st.plotly_chart(px.bar(x=s.values,y=s.index,orientation='h',color=(s.values>0).astype(str),
        color_discrete_map={'True':'#2e7d32','False':'#c62828'},labels={'x':'Push toward predicted class (SHAP)','y':''},height=330).update_layout(showlegend=False), width='stretch')

# ---- 2 Machine insights
with t2:
    st.subheader("Efficiency profile per machine")
    prof = f.groupby('Machine_ID').Pred.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=classes,fill_value=0)
    prof['Score']=prof.Medium*0.5+prof.High
    st.plotly_chart(px.bar(prof.reset_index().melt('Machine_ID',classes,var_name='Class',value_name='Share'),x='Machine_ID',y='Share',color='Class',color_discrete_map=COL,height=350), width='stretch')
    c1,c2 = st.columns(2); c1.write("**Best 5 machines**"); c1.dataframe(prof.sort_values('Score',ascending=False).head(5).round(3))
    c2.write("**Worst 5 machines**"); c2.dataframe(prof.sort_values('Score').head(5).round(3))
    st.subheader("Daily classification trend")
    day = f.assign(Day=f.Datetime.dt.date).groupby('Day').Pred.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=classes,fill_value=0)
    st.plotly_chart(px.area(day,color_discrete_map=COL,height=300), width='stretch')

# ---- 3 Explainability
with t3:
    st.subheader("Global feature importance (mean |SHAP|, XGBoost, 2,000-row test sample)")
    cls = st.radio("Class", ['Overall']+classes, horizontal=True)
    top = imp[cls].sort_values().tail(12)
    st.plotly_chart(px.bar(x=top.values,y=top.index,orientation='h',labels={'x':'mean |SHAP|','y':''},height=420), width='stretch')
    st.info("Production speed and error rate (and their ratio) drive the classification. In this dataset the label is almost entirely a function of those two columns, so other sensors and network metrics add little.")
    st.subheader("What changed? Efficient vs. Low readings (selected data)")
    cmp = f.groupby('Pred')[['Speed','Error_Rate','Defect_Rate','Temp','Vibration','Latency','Packet_Loss']].mean().T.round(2)
    st.dataframe(cmp)

# ---- 4 Operational monitoring
with t4:
    c1,c2 = st.columns(2)
    m = f.groupby('Operation_Mode').Pred.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=classes,fill_value=0)
    c1.subheader("Efficiency by operation mode")
    c1.plotly_chart(px.bar(m.reset_index().melt('Operation_Mode',classes,var_name='Class',value_name='Share'),x='Operation_Mode',y='Share',color='Class',color_discrete_map=COL,height=350), width='stretch')
    net = ['Latency','Packet_Loss','Network_Reliability']; sen = ['Temp','Vibration','Power','Vib_Stability','Temp_Stability']; prod=['Speed','Error_Rate','Defect_Rate']
    ii = imp['Overall']
    grp = pd.Series({'Production & quality':ii[prod+['Error_to_Output','Defect_to_Output','Energy_per_Unit']].sum(),
                     'Sensors':ii[sen+['Thermal_Vib_Stress']].sum(),'Network':ii[net].sum()})
    c2.subheader("Network vs sensor vs production impact")
    c2.plotly_chart(px.bar(x=grp.index,y=grp.values,labels={'x':'','y':'Total mean |SHAP|'},height=350), width='stretch')
    st.subheader("Efficiency vs network reliability")
    b = f.assign(NetBin=pd.cut(f.Network_Reliability,[0,.5,.7,.85,1.0])).groupby('NetBin',observed=True).Pred.value_counts(normalize=True).unstack(fill_value=0)
    b.index=b.index.astype(str); st.dataframe(b.round(3))

# ---- 5 Model report
with t5:
    rows = [{'Model':k,'Accuracy':v['accuracy'],'Macro F1':v['macro_f1'],'F1 Low':v['f1_per_class']['Low'],
             'F1 Medium':v['f1_per_class']['Medium'],'F1 High':v['f1_per_class']['High'],'CV Macro-F1 std':v.get('cv_macro_f1_std')}
            for k,v in metrics.items() if 'accuracy' in v and not k.startswith('leak')]
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
    lk = metrics['leak_check_tree_speed_error_only']
    st.warning(f"Leakage check: a depth-4 decision tree using ONLY Speed and Error_Rate reaches accuracy {lk['accuracy']:.4f}. "
               "The label is a deterministic rule (High: speed>400 & error<2%; Medium: speed>200 & error<5%; else Low), so high model scores reflect rule recovery, not real-world forecasting skill.")
