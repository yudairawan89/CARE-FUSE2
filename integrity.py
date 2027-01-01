from stats import *
a=read('validation');c=read('new_cal')
assert len(a)==6000 and a.groupby('variant').size().to_dict()=={'GPT35':3000,'human':3000}
for key in ['manifest','new_manifest']:
 m=read(key);assert set(a.hash).isdisjoint(m['hash'])
if (H/'previous/data/manifest.csv').exists():
 assert set(a.hash).isdisjoint(read('previous/data/manifest').text_sha256)
if (H/'previous/data/legacy_hashes.json').exists():
 assert set(a.hash).isdisjoint(get('previous/data/legacy_hashes.json'))
for d in [a,c,read('new_test'),read('sage'),read('external')]:
 np.testing.assert_allclose(d.Dual,(d.Word+d.Char)/2,atol=1e-10)
 np.testing.assert_allclose(d.HStar,.20*d.Hybrid+.80*d.Discourse,atol=1e-10)
 np.testing.assert_allclose(d.V52R,.35*d.HStar+.15*d.Adapter+.50*d.Dual,atol=1e-10)
 np.testing.assert_allclose(d.V52,.8*d.Hybrid+.2*d.Adapter,atol=1e-10)
b=read('overlap')
assert len(b)==32997 and b[b.hit & (b.generator=='source')].shape[0]==660
if (H/'previous/data/manifest.csv').exists() and (H/'previous/data/legacy_hashes.json').exists():
 hits=set(read('previous/data/manifest').text_sha256)|set(get('previous/data/legacy_hashes.json'))
 for m in ['manifest','new_manifest','validation']:hits.update(read(m).hash)
 assert np.array_equal(b.hash.isin(hits),b.hit)
 assert set(read('external').hash).isdisjoint(hits)
 assert b[b.hit].hash.isin(get('previous/data/legacy_hashes.json')).all()
print('Validation integrity, overlap and score identities PASS')
