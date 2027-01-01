"""Exploratory length-only baseline plus length-stratified conditional rates."""
from stats import *
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib
def train():
 a=pd.read_csv(H.parent/'more.csv.gz',keep_default_na=False)
 a['words']=a.text.str.split().str.len()
 f=a[a.stage=='fit']
 m=HistGradientBoostingClassifier(max_depth=2,max_iter=60,learning_rate=.05,min_samples_leaf=40,random_state=5307).fit(f[['words']],f.variant.eq('GPT35'))
 joblib.dump(m,H/'length.joblib')
 d=a[a.stage!='fit'].copy()
 d['margin']=m.decision_function(d[['words']])
 d[['hash','stage','variant','words','margin']].to_csv(H/'length_scores.csv',index=False)
def analyze():
 d=read('length_scores');t=read('new_test')
 k=get('new_cuts.json')['k'];h=np.sort(d[d.stage=='cal'].margin)[-k-1]
 q=t.merge(d,on=['hash','variant'],validate='one_to_one');assert len(q)==2400
 q['Length']=q.margin
 out=[]
 for v,r in q.groupby('variant'):
  for col in ['Length','V52R','V52','Dual','XGB']:
   cutoff=h if col=='Length' else get('new_cuts.json')['thresholds'][col]
   for b,x in [('all',r),('under150',r[r.words<150]),('150to249',r[(r.words>=150)&(r.words<250)]),('250plus',r[r.words>=250])]:
    out.append([v,col,b,*rates(x[col]>cutoff)])
 return pd.DataFrame(out,columns='variant model band hits n rate lo hi'.split())
if __name__=='__main__':
 if '--train' in sys.argv:train()
 elif '--verify' in sys.argv:pd.testing.assert_frame_equal(analyze(),read('by_length'))
 else:analyze().to_csv(H/'by_length.csv',index=False)
