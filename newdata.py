import pandas as pd,numpy as np,hashlib,unicodedata,json,subprocess,urllib.request
from pathlib import Path
r=Path(__file__).resolve().parent
def digest(s):return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',s).casefold().split()).encode()).hexdigest()
def load(n,repo,p,h):
 f=r.parent/n
 if not f.exists():urllib.request.urlretrieve('https://huggingface.co/datasets/'+repo+'/resolve/'+p+'?download=true',f)
 assert hashlib.sha256(f.read_bytes()).hexdigest()==h
 return pd.read_parquet(f) if n.endswith('parquet') else pd.read_csv(f,keep_default_na=False)
a=load('NicolaiSivesind.csv','NicolaiSivesind/ChatGPT-Research-Abstracts','07857e2a97571ab553421ed645ef470bef6fa05c/research_abstracts-final.csv','2f35d70de6d9f23c824dfef2d15917da0e17bfffc3a5e3e8d2c9f33ef0cf5fe2')
b=load('bilgehanertan.parquet','bilgehanertan/mimir-sage-paraphrased-arxiv','ff701f7dc142a1cd8104a662e370e349a28dcf9a/data/train-00000-of-00001.parquet','e873b633c59f7d7db177f2a5552c06d83ed55aba19d032e477ce768edd4fcd36')
seen=set(pd.read_csv(r/'previous/data/manifest.csv').text_sha256)|set(json.loads((r/'previous/data/legacy_hashes.json').read_text()))
rows=[]
for name,df,cols,versions in [('Abstract',a,['real_abstract','generated_abstract'],['human','GPT35']),('SAGE',b,['member','sage_deepseek','sage_gemini','sage_grok'],['human','DeepSeek','Gemini','Grok'])]:
 for i,v in enumerate(df[cols].itertuples(index=False,name=None)):
  if any(not isinstance(t,str) or len(t.split())<25 or '<<FACT_' in t for t in v):continue
  h=list(map(digest,v))
  if len(set(h))!=len(h) or set(h)&seen:continue
  seen.update(h);g=digest('care52'+h[0])
  rows.extend([[name,g,i,n,s,t] for n,s,t in zip(versions,h,v)])
q=pd.DataFrame(rows,columns='source group row variant hash text'.split()).sort_values(['group','variant']).reset_index(drop=True)
tmp=r.parent/'screen52';tmp.write_text(''.join(' '.join(t.split())+'\n' for t in q.text))
subprocess.run(['g++','-O3','-std=c++17',str(r/'previous/near.cpp'),'-o',str(tmp)+'.bin'],check=True)
hits=subprocess.check_output([str(tmp)+'.bin',str(tmp),str(tmp)],text=True)
drop=set()
for s in hits.splitlines():
 i,j,_=s.split(',');g=q.group[int(i)];u=q.group[int(j)]
 if g!=u:drop.add(max(g,u))
q=q[(~q.group.isin(drop))&(q.source=='Abstract')].copy()
ids=q.group.unique();assert len(ids)==9984
old=pd.read_csv(r/'manifest.csv');assert set(ids[:2200])==set(old[old.source=='Abstract'].group)
parts=[]
for name,lo,hi in [('fit',2200,4000),('cal',4000,5500),('test',5500,6700)]:
 x=q[q.group.isin(ids[lo:hi])].copy();x['stage']=name
 if name=='cal':x=x[x.variant=='human']
 parts.append(x)
d=pd.concat(parts);assert not set(d.hash)&set(old.hash)
d.drop(columns='text').to_csv(r/'new_manifest.csv',index=False)
d.to_csv(r.parent/'more.csv.gz',index=False)
