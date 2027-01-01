from stats import *
import csv
def save(i,rows):
 p=H/'tables'/f'Table{i}.csv'
 if '--verify' in sys.argv:
  with p.open() as f:assert list(csv.reader(f))==[list(map(str,r)) for r in rows]
 else:
  with p.open('w') as f:csv.writer(f).writerows(rows)
def pc(x):return f'{100*x:.2f}'
d=read('metrics')
r=[['Panel','Text','n','Transferred','Local','Change (pp)']]
for s,v in [('SAGE','human'),('SAGE','DeepSeek'),('SAGE','Gemini'),('SAGE','Grok'),('Abstract','human'),('Abstract','GPT35')]:
 a,b=[d.query('source==@s and variant==@v and model==@m').iloc[0] for m in ['Hybrid_old','Hybrid']]
 r.append([s,dict(human='Source',GPT35='GPT-3.5').get(v,v),a.n,*[f'{z.hits} ({pc(z.rate)}%)' for z in (a,b)],pc(b.rate-a.rate)])
save(1,r)
d=read('new_metrics')
models={'XGB':'XGBoost','CARE':'CARE','Hybrid':'Hybrid','Adapter':'Logistic','V52':'Base','Word':'Word SVM','Char':'Char. SVM','Dual':'Dual SVM','V52R':'CARE-Fuse'}
r=[['Detector','Cutoff','TP','FP','Recall (%)','FPR (%)','AUC']]
q=[['Detector','Local TP','Local FP','TP at 6 FP','Recall (%)']]
for m,n in models.items():
 a,b=[d.query('model==@m and variant==@v').iloc[0] for v in ['GPT35','human']]
 r.append([n,f'{a.threshold:.4f}',a.hits,b.hits,pc(a.rate),pc(b.rate),f'{a.auc:.5f}'])
 assert b.six_error_diagnostic==6
 if m in ['XGB','V52','Word','Char','Dual','V52R']:q.append([n,a.hits,b.hits,a.six_error_diagnostic,pc(a.six_error_diagnostic/a.n)])
save(2,r)
r=[['Comparator','Gained','Lost','Δ (pp)','95% interval (pp)','Exact p']]
for a in read('new_paired').itertuples():
 if a.variant=='GPT35':r.append([models[a.reference],a.wins,a.losses,pc(a.delta),pc(a.low)+' to '+pc(a.high),'<0.001' if a.p<.001 else f'{a.p:.3f}'])
save(3,r)
d=read('by_length')
r=[['Words','Generated','Base (%)','Dual (%)','CARE-Fuse (%)','FP / sources']]
for b,k in zip(['under150','150to249','250plus'],['<150','150–249','≥250']):
 a,c,e,f=[d.query('model==@m and variant==@v and band==@b').iloc[0] for m,v in [('V52','GPT35'),('Dual','GPT35'),('V52R','GPT35'),('V52R','human')]]
 r.append([k,a.n,pc(a.rate),pc(c.rate),pc(e.rate),f'{f.hits} / {f.n}'])
save(4,r);save(5,q)
print('Five manuscript tables checked')
