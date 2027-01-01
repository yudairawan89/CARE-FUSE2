from refine import *
t=pd.read_csv(H.parent/'fresh52.csv.gz',keep_default_na=False).query("source=='SAGE' and stage=='test'").reset_index(drop=True)
b=pd.read_csv(H/'test.csv',float_precision='round_trip').query("source=='SAGE'").reset_index(drop=True)
assert t.hash.tolist()==b.hash.tolist()
for k,(v,m,u,s) in zip(['Word','Char'],joblib.load(H/'refined.joblib')):
 b[k]=(m.decision_function(v.transform(canonical(t.text)))-u)/s
b['Dual']=(b.Word+b.Char)/2
dv,dm,du,ds=joblib.load(H/'discourse.joblib')
b['Discourse']=(dm.decision_function(dv.transform(canonical(t.text)))-du)/ds
b['HStar']=.20*b.Hybrid+.80*b.Discourse
b['V52R']=.35*b.HStar+.15*b.Adapter+.50*b.Dual
b.to_csv(H/'sage.csv',index=False)
