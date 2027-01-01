from refine import *
d=pd.read_csv(H.parent/'ax/panel.csv.gz',keep_default_na=False)
assert d.hash.tolist()==pd.read_csv(H/'raid_manifest.csv').hash.tolist()
p=['raid_plan.md','raid_manifest.csv','new_cuts.json','refined.joblib','adapter.joblib','raid_panel.py','raid_score.py','encoder.py']
put(H/'raid_lock.json',{k:sha(H/k) for k in p})
scores=[]
for j in range(0,len(d),350):
 z=refined(d.text.iloc[j:j+350])
 z['Compact']=.8*z.Dual+.2*z.Adapter
 scores.append(z);print(j,flush=True)
pd.concat([d[['hash']],pd.concat(scores,ignore_index=True)],axis=1).to_csv(H/'raid_margins.csv',index=False)
