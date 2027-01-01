from refine import *
import concurrent.futures
root=H.parent/'ax'
def run(i):
 u=q.iloc[i:i+210]
 v=refined(u.text)
 v['Compact']=.8*v.Dual+.2*v.Adapter
 print(i,flush=True);return v
if __name__=='__main__':
 ctx={'__file__':str(H/'raid_panel.py')}
 exec((H/'raid_panel.py').read_text().split('q=q.iloc[:3500]')[0],ctx)
 a=ctx['q'].reset_index(drop=True)
 assert a.hash.iloc[:3500].tolist()==pd.read_csv(H/'raid_manifest.csv').hash.tolist()
 q=a.iloc[3500:].reset_index(drop=True)
 assert len(q)==2090 and q.group.nunique()==418
 q.drop(columns='text').to_csv(H/'extra_manifest.csv',index=False)
 q.to_csv(root/'reserve.csv.gz',index=False)
 d=pd.read_csv(H/'raid_margins.csv',float_precision='round_trip')
 d['Distil']=pd.read_csv(H/'probe_test.csv',float_precision='round_trip').score
 controls=pd.read_csv(H/'raid_manifest.csv').variant=='human'
 cols=['V52','Word','Dual','Compact','V52R','Distil']
 put(H/'local_lock.json',dict(hashes={k:sha(H/k) for k in ['local_plan.md','local_run.py','extra_manifest.csv','raid_margins.csv','probe_test.csv','raid_lock.json']},cuts={n:float(d.loc[controls,n].max()) for n in cols}))
 with concurrent.futures.ProcessPoolExecutor(max_workers=3) as p:b=pd.concat(list(p.map(run,range(0,len(q),210))),ignore_index=True)
 pd.concat([q[['hash']],b],axis=1).to_csv(H/'extra_margins.csv',index=False)
