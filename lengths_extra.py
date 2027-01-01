from stats import *
v=pd.read_csv(H.parent/'later.gz',keep_default_na=False)
v['words']=v.text.str.split().str.len()
v[['hash','words']].to_csv(H/'later_lengths.csv',index=False)
