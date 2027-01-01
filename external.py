from refine import *
import unicodedata,urllib.request
def source(n,h):
 f=H.parent/(n+'.parquet')
 if not f.exists():urllib.request.urlretrieve('https://huggingface.co/datasets/SpeedAI-Lab/SciDet-Bench/resolve/5f0b7d0b1d38952e49c08f0d8fdbfd4575c04187/data/'+f.name+'?download=true',f)
 assert sha(f)==h
 return pd.read_parquet(f)
def digest(t):return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',t).casefold().split()).encode()).hexdigest()
h=source('human','aa2185b19f2f5f36c82e5301d6419e1626ea3109ffde094c99b07bc0c6f3f3b9').rename(columns={'id':'human_id'})
a=source('ai','6924cfd729fd0e7ba45c6b4d7b27a7e5bcda1847b12e2ef9568b45a3bf931416')
a=a[a.generator.isin(['deepseek','llama','qwen','gemma'])&a.task.isin(['notes','direct_rewrite'])]
h=h[h.human_id.isin(a.groupby('human_id').size().loc[lambda v:v==8].index)].sort_values('human_id').drop_duplicates('paper_id')
a=a.merge(h.drop(columns=['text','label']),on='human_id')
d=pd.concat([h.assign(generator='source',task='source',id=h.human_id),a],ignore_index=True)
d['hash']=d.text.map(digest)
seen=set(pd.read_csv(H/'previous/data/manifest.csv').text_sha256)|set(get(H/'previous/data/legacy_hashes.json'))
for p in [H/'manifest.csv',H/'new_manifest.csv',H.parent/'later.gz']:seen.update(pd.read_csv(p).hash)
d=d[~d.paper_id.isin(d[d.hash.isin(seen)].paper_id)].reset_index(drop=True)
assert d.groupby('paper_id').size().eq(9).all()
print(len(d),flush=True)
z=[]
for j in range(0,len(d),300):
 z.append(refined(d.text.iloc[j:j+300]));print(j,flush=True)
pd.concat([d.drop(columns='text'),pd.concat(z,ignore_index=True)],axis=1).to_csv(H/'external.csv',index=False)
