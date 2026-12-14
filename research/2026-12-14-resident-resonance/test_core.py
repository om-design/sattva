import math, random, tempfile, unittest
from pathlib import Path
from core import Core,Config

class Tests(unittest.TestCase):
    def test_exact_backends_and_lazy(self):
        rng=random.Random(11); n=500; d=128; half=50.; threshold=1.0; floor=.125
        a=Core(Config(d,half,floor,threshold,'sparse')); b=Core(Config(d,half,floor,threshold,'packed'))
        features={str(i):set(rng.sample(range(d),rng.randint(4,24))) for i in range(n)}
        for key,f in features.items(): a.plant(key,f); b.plant(key,f)
        eager={key:0. for key in features}; pending=set(); last=0.
        for j in range(240):
            t=last+rng.randint(0,5); q=set(rng.sample(range(d),rng.randint(4,24)))
            expected=[]; tags=[]
            for key in sorted(features):
                before=eager[key]*2**(-(t-last)/half); eager[key]=before
                r=len(q & features[key])/math.sqrt(len(q)*len(features[key]))
                if r>=floor:
                    eager[key]+=r; expected.append(key)
                    if before<threshold<=eager[key] and key not in pending: tags.append(key); pending.add(key)
            ra,ta=a.ingest(str(j),q,t); rb,tb=b.ingest(str(j),q,t)
            self.assertEqual((ra,ta),(rb,tb)); self.assertEqual([x.well for x in ra],expected); self.assertEqual([x.well for x in ta],tags)
            for x in ra: self.assertAlmostEqual(x.after,eager[x.well],places=12)
            last=t
        for k,s in eager.items(): self.assertAlmostEqual(a.score_at(k,last),s,places=12)
    def test_dormancy_and_rearm(self):
        c=Core(Config(16,10,0,1.1)); c.plant('a',[0,1]); c.plant('dormant',[9,10]);
        self.assertEqual(c.ingest('1',[0],0)[1],[])
        self.assertEqual(len(c.ingest('2',[0],1)[1]),1)
        self.assertEqual(c.ingest('3',[0],2)[1],[])
        self.assertIsNone(c.wells['dormant'].last)
        before=c.wells['a'].score; c.score_at('a',1000); self.assertEqual(c.wells['a'].score,before)
        c.acknowledge('a'); c.ingest('4',[0],100); self.assertEqual(len(c.ingest('5',[0],101)[1]),1)
    def test_checkpoint_and_backend_switch(self):
        c=Core(Config(16,10,0,1.1)); c.plant('a',[0,1],'source:1'); c.ingest('1',[0],0); c.ingest('2',[0],1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.json'; c.save(p); b=Core.load(p,'packed'); self.assertEqual(c.pending,b.pending)
            self.assertEqual(c.ingest('3',[1],12),b.ingest('3',[1],12)); self.assertEqual(b.wells['a'].detail_ref,'source:1')
    def test_validation_and_observer(self):
        c=Core(Config(16)); c.plant('a',[1]); c.ingest('1',[1],5); before=c.observe(); self.assertEqual(c.observe(),before)
        with self.assertRaises(ValueError): c.ingest('bad',[1],4)
        with self.assertRaises(ValueError): c.plant('bad',[16])
        self.assertEqual(c.observe(),before)

if __name__=='__main__': unittest.main(verbosity=2)
