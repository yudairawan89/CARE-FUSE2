from stats import *
import urllib.request,onnx,onnxruntime as ort,tokenizers,os,time,joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
os.environ['TOKENIZERS_PARALLELISM']='false'
root=H.parent/'ax';root.mkdir(exist_ok=True)
for f,s,h in [('db.onnx','onnx/model_quantized.onnx','52ff4db0aaa896d9af790a1464373a77923dcd27d0479859f429598c888d8b09'),('tokenizer.json','tokenizer.json','d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66')]:
 if not (root/f).exists():urllib.request.urlretrieve('https://huggingface.co/Xenova/distilbert-base-uncased/resolve/5d73105e39e322b779ff7a8fcd11530fa579165b/'+s+'?download=true',root/f)
 assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
tok=tokenizers.Tokenizer.from_file(str(root/'tokenizer.json'));tok.enable_truncation(max_length=128)
m=onnx.load(root/'db.onnx');name='/distilbert/transformer/layer.5/output_layer_norm/Add_1_output_0'
del m.graph.output[:];m.graph.output.append(onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,['batch_size','sequence_length',768]))
opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1;opt.log_severity_level=3
model=ort.InferenceSession(m.SerializeToString(),sess_options=opt,providers=['CPUExecutionProvider'])
def embed(a):
 z=[];start=time.time()
 for i,t in enumerate(a.text):
  x=np.array([tok.encode(' '.join(t.split())).ids],dtype=np.int64)
  y=model.run(None,dict(input_ids=x,attention_mask=np.ones_like(x)))[0]
  z.append(y[0].mean(0))
  if i%300==0:print(i,time.time()-start,flush=True)
 return normalize(np.array(z))
if __name__=='__main__':
 if sys.argv[1]=='fit':
  d=pd.read_csv(H.parent/'more.csv.gz',keep_default_na=False)
  a=d[d.stage=='fit'];b=d[d.stage=='cal'];X=embed(a);Y=embed(b)
  lr=LogisticRegression(C=5,random_state=5307,solver='liblinear',max_iter=500).fit(X,a.variant.eq('GPT35').values)
  joblib.dump(lr,H/'encoder_head.joblib')
  pd.DataFrame({'hash':b.hash,'score':lr.decision_function(Y)}).to_csv(H/'encoder_cal.csv',index=False)
 else:
  d=pd.read_csv(root/'panel.csv.gz',keep_default_na=False)
  lr=joblib.load(H/'encoder_head.joblib')
  pd.DataFrame({'hash':d.hash,'score':lr.decision_function(embed(d))}).to_csv(H/'encoder_test.csv',index=False)
