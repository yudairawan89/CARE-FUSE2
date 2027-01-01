from refine import *
import time,resource
q=pd.read_csv(H.parent/'more.csv.gz',keep_default_na=False)
z=q[q.stage!='fit'].reset_index(drop=True)
scores=z[['hash']].copy();cost=[]
for n in [600,1800]:
 d=q[q.stage=='fit'].iloc[:2*n]
 assert d.group.nunique()==n
 y=d.variant.eq('GPT35').values
 v=TfidfVectorizer(analyzer='word',ngram_range=(1,2),sublinear_tf=True,min_df=4,max_features=85000)
 x=v.fit_transform(canonical(d.text));u=v.transform(canonical(z.text))
 for k,m in [('LR',LogisticRegression(C=5,solver='liblinear',max_iter=500,random_state=5307)),('SVM',LinearSVC(C=2,random_state=5307,dual=True,max_iter=3000)),('Tree',xgb.XGBClassifier(n_estimators=160,max_depth=4,learning_rate=.04,tree_method='hist',n_jobs=1,random_state=5307))]:
  a=time.process_time();m.fit(x,y);sec=time.process_time()-a
  start=time.process_time()
  scores[k+str(n)]=m.predict(u,output_margin=True) if k=='Tree' else m.decision_function(u)
  cost.append([k,n,x.shape[1],sec,time.process_time()-start]);print(cost[-1],flush=True)
scores.to_csv(H/'matched.csv',index=False)
pd.DataFrame(cost,columns=['model','pairs','columns','fit_cpu_s','score_cpu_s']).to_csv(H/'matched_cost.csv',index=False)
