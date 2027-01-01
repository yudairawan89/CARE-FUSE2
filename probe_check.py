"""Verify the contextual probe fit against stored training embeddings."""
from stats import *
from sklearn.linear_model import LogisticRegression
import joblib
a=np.load(H/'features/probe.npz')
d=read('new_manifest').query("stage=='fit'")
assert d.hash.tolist()==a['hash'].tolist() and a['X'].shape==(3600,768)
m=LogisticRegression(C=5,random_state=5307,solver='liblinear',max_iter=500).fit(a['X'],d.variant.eq('GPT35').values)
ref=joblib.load(H/'probe.joblib')
np.testing.assert_allclose(m.decision_function(a['X']),ref.decision_function(a['X']),atol=1e-6)
print('DistilBERT probe training check PASS')
