"""An illustrative numerical stream, not a semantic training experiment."""
from core import Core,Config
from dataclasses import asdict
from pathlib import Path
import json

c=Core(Config(dimension=64,half_life=20,tag_threshold=1.1))
c.plant('W1',[1,2,3,4],'example:W1')
c.plant('W2',[8,9,10,11],'example:W2')
c.plant('W3',[1,8,17,18],'example:W3')
c.plant('W4',[50,51],'example:W4')
rows=[]
for t,e,s,f in [(0,'E1','A',[1,19]),(1,'E2','B',[2,20]),(2,'E3','C',[3,21]),(3,'E4','D',[4,22]),(4,'E5','B',[8,30]),(30,'E6','A',[12,13])]:
    responses,tags=c.ingest(e,f,t,s)
    rows.append(dict(time=t,event=e,stream=s,responses=[asdict(x) for x in responses],tags=[asdict(x) for x in tags]))
assert len(c.pending)==1 and 'W1' in c.pending
assert c.wells['W4'].last is None
out={'config':asdict(c.config),'events':rows,'observer':c.observe(),'scores_at_t30':{k:c.score_at(k,30) for k in c.wells},'dormant_last_update':c.wells['W4'].last}
root=Path(__file__).resolve().parent
(root/'demo-results.json').write_text(json.dumps(out,indent=2)+'\n')
c.save(root/'demo-checkpoint.json')
print(json.dumps(out,indent=2))
