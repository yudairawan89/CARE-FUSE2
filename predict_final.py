from refine import *
def check():
 a=pd.read_csv(H.parent/'more.csv.gz',keep_default_na=False).query("stage=='test'").iloc[:12]
 y=refined(a.text);ref=pd.read_csv(H/'new_test.csv',float_precision='round_trip').iloc[:12]
 assert list(a.hash)==list(ref.hash)
 np.testing.assert_allclose(y,ref[y.columns],atol=1e-6)
 print('Direct inference verified')
if __name__=='__main__':
 if sys.argv[1:]==['--check']: check()
 elif len(sys.argv)<2:sys.exit('python predict_final.py file.txt ...')
 else:
  h=get(H/'new_cuts.json')['thresholds']['V52R']
  for n,v in zip(sys.argv[1:],refined([Path(p).read_text() for p in sys.argv[1:]]).V52R):
   print(json.dumps(dict(model='CARE-Fuse',file=n,score=v,cutoff=h,flag=bool(v>h))))
