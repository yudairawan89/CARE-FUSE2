from stats import *
import csv,unicodedata,urllib.request,subprocess,re
root=H.parent/'ax';root.mkdir(exist_ok=True)
p=root/'raid.csv'
if not p.exists():urllib.request.urlretrieve('https://dataset.raid-bench.xyz/train_none.csv',p)
assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()=='c5467bca6fc7f5c728c676450c7f84ce401df6c6ccc6d82c47e3b5f3c6d6fce4'
def norm(t):return ' '.join(unicodedata.normalize('NFKC',t).casefold().split())
def digest(t):return hashlib.sha256(norm(t).encode()).hexdigest()
def title(t):return re.sub(r'\W','',norm(t))
legacy=set(get('previous/data/legacy_hashes.json'))
seen=set(pd.read_csv(H/'previous/data/manifest.csv').text_sha256)
for n in ['manifest','new_manifest','validation','external']:seen.update(read(n).hash)
a=pd.read_csv(H.parent/'NicolaiSivesind.csv',keep_default_na=False)
titles=set(a.title.map(title))
seen.update(digest(t) for t in [*a.real_abstract,*a.generated_abstract])
g={};bad=set();past=set();mt=set();models=['human','chatgpt','gpt4','llama-chat','mistral-chat']
with p.open() as f:
 for r in csv.DictReader(f):
  if r['domain']!='abstracts':break
  assert r['attack']=='none'
  k=r['source_id'];m=r['model'];h=digest(r['generation']);g.setdefault(k,{})
  if h in legacy:past.add(k)
  if h in seen:bad.add(k)
  if title(r['title']) in titles:mt.add(k)
  if m=='human' or (m in models and r['decoding']=='sampling' and r['repetition_penalty']=='no'):
   assert m not in g[k];g[k][m]=r
assert len(g)==1766
rows=[];taken=set()
for k in sorted(g,key=digest):
 if k in bad|past|mt:continue
 b=g[k]
 if len(b)!=5 or len(set(b[m]['prompt'] for m in models[1:]))!=1:continue
 toks=[digest(b[m]['generation']) for m in models];ti=title(b['human']['title'])
 if len(set(toks))<5 or set(toks+[ti])&taken or min(len(b[m]['generation'].split()) for m in models)<25:continue
 taken.update(toks+[ti])
 for m,h in zip(models,toks):
  r=b[m];rows.append([k,r['id'],digest(ti),m,h,len(r['generation'].split()),r['generation']])
q=pd.DataFrame(rows,columns='group record title_hash variant hash words text'.split())
log=dict(all=len(g),historical=len(past),additional=len((bad|mt)-past),complete=len(q)//5)
print(log,flush=True)
ref=pd.read_csv(H.parent/'public/v5/scihra_detect.csv',usecols=['hgt','art','agt'],keep_default_na=False)
older=pd.read_csv(H.parent/'fresh52.csv.gz',keep_default_na=False)
for f,data in [('prior',[*ref.hgt,*ref.art,*ref.agt,*older.text,*a.real_abstract,*a.generated_abstract]),('current',q.text)]:
 (root/f).write_text(''.join(norm(t)+'\n' for t in data))
exe=str(root/'near');subprocess.run(['g++','-O3','-std=c++17',str(H/'previous/near.cpp'),'-o',exe],check=True)
drop=set()
for f in ['prior','current']:
 for line in subprocess.check_output([exe,str(root/f),str(root/'current')],text=True).splitlines():
  i,j,_=line.split(',');i=int(i);j=int(j)
  if f=='prior':drop.add(q.group[i])
  elif q.group[i]!=q.group[j]:drop.add(q.group[max(i,j)])
q=q[~q.group.isin(drop)];log.update(near=len(drop),eligible=len(q)//5)
q=q.iloc[:3500].reset_index(drop=True);log['included']=len(q)//5;print(log)
q.drop(columns='text').to_csv(H/'raid_manifest.csv',index=False);q.to_csv(root/'panel.csv.gz',index=False)
(H/'raid_filter.json').write_text(json.dumps(log,indent=2))
