"""SATTVA resident resonance core. Standard library only; no semantic encoder."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import sqrt, isfinite, exp2
from pathlib import Path
import json
import os
import tempfile
from time import perf_counter_ns

@dataclass(frozen=True)
class Config:
    dimension: int = 1024
    half_life: float = 100.0
    response_floor: float = 0.0
    tag_threshold: float = 1.0
    backend: str = 'sparse'
    def __post_init__(self):
        if not isinstance(self.dimension,int) or self.dimension <= 0: raise ValueError('positive integer dimension required')
        if not isfinite(self.half_life) or self.half_life <= 0: raise ValueError('positive finite half_life required')
        if not 0 <= self.response_floor <= 1: raise ValueError('response_floor must be in [0,1]')
        if not isfinite(self.tag_threshold) or self.tag_threshold <= 0: raise ValueError('positive finite tag_threshold required')
        if self.backend not in ('sparse','packed'): raise ValueError('unknown backend')

@dataclass
class Well:
    features: tuple
    detail_ref: str | None = None
    score: float = 0.0
    last: float | None = None

@dataclass(frozen=True)
class Response:
    well: str
    resonance: float
    before: float
    after: float

@dataclass(frozen=True)
class Tag:
    well: str
    time: float
    event: str
    stream: str | None
    score: float

class Core:
    def __init__(self, config=Config()):
        self.config = config
        self.wells = {}
        self.pending = {}
        self.clock = None
        self._postings = defaultdict(set)
        self._packed = {}
        self.metrics = Counter()

    def _features(self, features):
        f = tuple(sorted(set(features)))
        if not f or any(type(i) is not int or not 0 <= i < self.config.dimension for i in f):
            raise ValueError('nonempty integer feature set within dimension required')
        return f

    @staticmethod
    def _mask(features):
        return sum(1 << i for i in features)

    def _index(self, key, features):
        if self.config.backend == 'sparse':
            for i in features: self._postings[i].add(key)
        else: self._packed[key] = self._mask(features)

    def plant(self, key, features, detail_ref=None):
        """Register a shallow or established representation; existing states stay intact."""
        if not isinstance(key,str) or not key or key in self.wells: raise ValueError('new nonempty well id required')
        if detail_ref is not None and not isinstance(detail_ref,str): raise ValueError('detail_ref must be a string')
        f = self._features(features)
        self.wells[key] = Well(f, detail_ref)
        self._index(key,f)

    def _time(self,t):
        t = float(t)
        if not isfinite(t) or (self.clock is not None and t < self.clock): raise ValueError('time must be finite and nondecreasing')
        return t

    def _decay(self,w,t):
        if w.last is None: return 0.0
        return w.score * exp2(-(t-w.last)/self.config.half_life)

    def score_at(self,key,t):
        return self._decay(self.wells[key],self._time(t))

    def _matches(self,f):
        """Exact positive binary cosine correspondence; no lossy screening."""
        if self.config.backend == 'sparse':
            counts=Counter()
            for i in f:
                bucket=self._postings.get(i,())
                self.metrics['posting_visits'] += len(bucket)
                counts.update(bucket)
        else:
            mask=self._mask(f)
            counts={key:(mask & bits).bit_count() for key,bits in self._packed.items()}
            self.metrics['packed_intersections'] += len(counts)
        self.metrics['candidate_scores'] += sum(c>0 for c in counts.values())
        for key,n in counts.items():
            if n:
                value=n/sqrt(len(f)*len(self.wells[key].features))
                if value >= self.config.response_floor: yield key,value

    def ingest(self, event, features, t, stream=None):
        """One incoming activity. Returns correspondence and new deferred tags, not analysis."""
        if not isinstance(event,str) or not event: raise ValueError('event reference required')
        if stream is not None and not isinstance(stream,str): raise ValueError('stream must be a string')
        t=self._time(t); f=self._features(features)
        started=perf_counter_ns(); self.clock=t
        responses=[]; tags=[]
        for key,r in sorted(self._matches(f)):
            w=self.wells[key]; before=self._decay(w,t); after=before+r
            w.score=after; w.last=t
            responses.append(Response(key,r,before,after))
            if before < self.config.tag_threshold <= after and key not in self.pending:
                tag=Tag(key,t,event,stream,after); self.pending[key]=tag; tags.append(tag)
        self.metrics.update(events=1,responses=len(responses),trace_updates=len(responses),tags=len(tags),ingest_ns=perf_counter_ns()-started)
        return responses,tags

    def acknowledge(self,key):
        """Release a completed investigation tag; does not alter a well or its trace."""
        return self.pending.pop(key)

    def observe(self):
        """Read-only counters and outstanding tags; no sweep over dormant wells."""
        return {'wells':len(self.wells),'pending_tags':len(self.pending),'clock':self.clock,**dict(self.metrics)}

    def save(self,path):
        """Atomic portable checkpoint; backing detail and event streams remain external."""
        state={'version':1,'config':asdict(self.config),'clock':self.clock,
               'wells':{k:asdict(w) for k,w in self.wells.items()},
               'pending':{k:asdict(v) for k,v in self.pending.items()},'metrics':dict(self.metrics)}
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.')
        try:
            with os.fdopen(fd,'w') as f: json.dump(state,f,allow_nan=False); f.flush(); os.fsync(f.fileno())
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)

    @classmethod
    def load(cls,path,backend=None):
        state=json.loads(Path(path).read_text())
        if state['version']!=1: raise ValueError('unsupported checkpoint')
        config=state['config'];
        if backend is not None: config['backend']=backend
        c=cls(Config(**config))
        for key,w in state['wells'].items():
            c.plant(key,w['features'],w['detail_ref']); c.wells[key].score=w['score']; c.wells[key].last=w['last']
        c.clock=state['clock']; c.pending={k:Tag(**v) for k,v in state['pending'].items()}; c.metrics.update(state['metrics'])
        return c
