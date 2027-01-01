from stats import *
rows=[]
for name,t,k,p,h in [('SAGE',read('cal').query("source=='SAGE'"),'Hybrid',.01,get('cuts.json')['SAGE']['Hybrid']),('Abstract',read('cal').query("source=='Abstract'"),'Hybrid',.01,get('cuts.json')['Abstract']['Hybrid']),('Later',read('new_cal'),'V52',.005,get('new_cuts.json')['thresholds']['V52']),('Later',read('new_cal'),'V52R',.005,get('new_cuts.json')['thresholds']['V52R'])]:
 n=len(t);i=np.flatnonzero(binom.cdf(np.arange(n),n,p)<=.05)[-1];x=t.sort_values(k,ascending=False).iloc[i]
 assert x[k]==h
 rows.append([name,k,n,p,i+1,h,x.hash,binom.cdf(i,n,p),binom.cdf(i+1,n,p)])
a=pd.DataFrame(rows,columns='sample model n target rank cutoff hash cdf next_cdf'.split())
if '--verify' in sys.argv:pd.testing.assert_frame_equal(a,read('rank_check'))
else:a.to_csv(H/'rank_check.csv',index=False)
