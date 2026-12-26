import csv,hashlib,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analyze import read,output

def simulate(rows,capacity,grouped):
    last={};now=0;hits=0
    for row in rows:
        for group in ([row] if grouped else [[e] for e in row]):
            now+=1
            hits+=sum(e in last for e in group)
            for e in group:last[e]=now
            while len(last)>capacity:
                del last[min(last,key=lambda e:(last[e],e))]
    return hits

class Archive(unittest.TestCase):
    def test_inputs(self):
        manifest=read(ROOT/'raw/original-sha256.json')
        for name,k in [('routes2/data/routes.json','routes.json'),('routes3/data/routes.json','routes.json'),
                      ('oracle/hashes.json','hashes.json'),('fp32-v2/reference.npz','reference.npz')]:
            self.assertEqual(read(ROOT/'freeze.json')['files']['evidence/'+k],manifest[name])
        digest=read(ROOT/'evidence/hashes.json')
        self.assertEqual(len(digest['projections']),180)
        self.assertEqual(digest['bytes'],60*3*2048*1408*2)
        self.assertEqual(digest['digest'],hashlib.sha256(json.dumps(digest['projections'],sort_keys=True,separators=(',',':')).encode()).hexdigest())
        for arm in ['metal','mlx']:
            p=ROOT/'preflight'/('pilot-'+arm)
            self.assertEqual(json.loads((p/'stdout').read_text().splitlines()[-1])['verified'],180)
            self.assertEqual(read(p/'record.json')['exit'],0)
    def test_lru_all_phases(self):
        n=0
        for path in (ROOT/'raw').glob('s*/stdout'):
            for line in path.read_text().splitlines():
                x=json.loads(line)
                if x['kind']!='trial':continue
                grouped=x['arm']=='metal' and not x['case'].startswith('serial')
                routes=x['route_ids'];slots=x['slots']
                h=simulate(routes,slots,grouped)
                if x['stage']=='repeat':h=simulate(routes*2,slots,grouped)-h
                self.assertEqual(h,x['delta']['hits'])
                self.assertEqual(4*len(routes)-h,x['delta']['misses'])
                n+=1
        self.assertEqual(n,384)
    def test_reproducibility(self):
        with (ROOT/'results/workers.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        values={arm:{x['vector_sha256'] for x in rows if x['arm']==arm} for arm in ['metal','mlx','grouped']}
        self.assertEqual(len(rows),24)
        self.assertEqual([len(v) for v in values.values()],[1,1,1])
        self.assertEqual(values['mlx'],values['grouped'])
        self.assertNotEqual(values['mlx'],values['metal'])
    def test_archive_as_recorded(self):
        output(ROOT/'raw',ROOT/'results',True)
    def test_negative_controls(self):
        rows=[[1,2,3,4],[5,6,7,8],[9,1,2,3]]
        self.assertEqual(simulate(rows,8,True),3)
        self.assertEqual(simulate(rows,8,False),0)
        self.assertEqual(simulate(rows,12,False),3)
        self.assertEqual(simulate([[0,1,2,3]]*16,8,True),60)
if __name__=='__main__':unittest.main()
