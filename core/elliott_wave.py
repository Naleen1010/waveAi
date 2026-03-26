"""
WaveAI Pro — Advanced Elliott Wave Engine v2
Extended: wave degree, extensions, diagonal triangles, corrective classification.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

from config.settings import ELLIOTT_RULES
from core.fibonacci import FibonacciCalculator as Fib


class WavePhase(IntEnum):
    UNKNOWN = 0; IMPULSE = 1; CORRECTIVE = 2

class WaveDegree(IntEnum):
    MINOR = 0; INTERMEDIATE = 1; PRIMARY = 2

class CorrType(IntEnum):
    UNKNOWN = 0; ZIGZAG = 1; FLAT = 2; TRIANGLE = 3

@dataclass
class SwingPoint:
    index: int; price: float; kind: str; timestamp: Optional[object] = None

@dataclass
class WaveLabel:
    number: str; start: SwingPoint; end: SwingPoint
    direction: int; length: float; retrace: float
    fib_valid: bool; extended: bool = False

@dataclass
class WaveCount:
    phase:              WavePhase  = WavePhase.UNKNOWN
    waves:              List[WaveLabel] = field(default_factory=list)
    current_wave:       str        = "?"
    current_wave_idx:   int        = 0
    confidence:         float      = 0.0
    rules_passed:       int        = 0
    rules_total:        int        = 0
    signal:             str        = "NEUTRAL"
    fib_levels:         Dict       = field(default_factory=dict)
    pivots:             List[SwingPoint] = field(default_factory=list)
    wave_labels_prices: Dict       = field(default_factory=dict)
    invalidation_level: Optional[float] = None
    projection_1618:    Optional[float] = None
    projection_2618:    Optional[float] = None
    wave_degree:        WaveDegree = WaveDegree.MINOR
    corrective_type:    CorrType   = CorrType.UNKNOWN
    extended_wave:      str        = ""
    truncated_5th:      bool       = False
    diagonal:           str        = ""
    description:        str        = ""


class SwingDetector:
    def __init__(self, order=5, min_move_pct=0.005):
        self.order = order; self.min_move = min_move_pct

    def detect(self, df):
        highs = df["high"].values; lows = df["low"].values
        hi    = set(argrelextrema(highs, np.greater_equal, order=self.order)[0])
        li    = set(argrelextrema(lows,  np.less_equal,    order=self.order)[0])
        sw    = []
        for i in range(len(df)):
            ts = df.index[i] if hasattr(df.index, '__iter__') else i
            if i in hi: sw.append(SwingPoint(i, highs[i], "high", ts))
            if i in li: sw.append(SwingPoint(i, lows[i],  "low",  ts))
        sw.sort(key=lambda s: s.index)
        sw = self._alt(sw); sw = self._filt(sw, df["close"].values[-1])
        return sw

    def _alt(self, sw):
        if not sw: return sw
        r = [sw[0]]
        for s in sw[1:]:
            if s.kind != r[-1].kind:
                r.append(s)
            elif s.kind=="high" and s.price > r[-1].price:
                r[-1] = s
            elif s.kind=="low"  and s.price < r[-1].price:
                r[-1] = s
        return r

    def _filt(self, sw, lp):
        if len(sw) < 2: return sw
        r = [sw[0]]
        for s in sw[1:]:
            if abs(s.price - r[-1].price) / max(r[-1].price,1e-9) >= self.min_move:
                r.append(s)
        return r


_TF_ORDERS   = {"1m":3,"5m":4,"15m":5,"1h":5,"4h":6,"1d":7,"1w":8}
_TF_MIN_MOVE = {"1m":0.001,"5m":0.002,"15m":0.003,"1h":0.004,"4h":0.006,"1d":0.010,"1w":0.020}
_TF_DEGREE   = {"1m":0,"5m":0,"15m":0,"1h":1,"4h":1,"1d":2,"1w":2}


class ElliottWaveEngine:
    def __init__(self, timeframe="4h"):
        self.degree    = WaveDegree(_TF_DEGREE.get(timeframe, 0))
        self.swing_det = SwingDetector(
            order=_TF_ORDERS.get(timeframe, 5),
            min_move_pct=_TF_MIN_MOVE.get(timeframe, 0.005)
        )
        self.timeframe = timeframe

    def analyze(self, df):
        if len(df) < 20: return WaveCount()
        pivots = self.swing_det.detect(df)
        if len(pivots) < 5: return WaveCount(pivots=pivots)
        wc = self._try_impulse(pivots, df)
        if wc.confidence < 0.50:
            abc = self._try_corrective(pivots, df)
            if abc.confidence > wc.confidence: wc = abc
        self._detect_extensions(wc)
        self._detect_diagonal(wc)
        wc.wave_degree = self.degree
        self._enrich_fib(wc, df)
        wc.description = self._describe(wc)
        return wc

    def _try_impulse(self, pivots, df):
        best = WaveCount(phase=WavePhase.IMPULSE)
        for start in range(max(0, len(pivots)-10), len(pivots)-5):
            pts = pivots[start:start+6]
            if len(pts) < 6: continue
            direction = 1 if pts[0].kind=="low" else (-1 if pts[0].kind=="high" else None)
            if direction is None: continue
            p = [x.price for x in pts]
            score, rp, rt = self._score_impulse(p, direction)
            if score > best.confidence:
                best = self._build_impulse(pts, p, direction, score, rp, rt)
        return best

    def _score_impulse(self, p, direction):
        rules = ELLIOTT_RULES["impulse"]; scores = []; passed = 0; total = 0
        w1=abs(p[1]-p[0]); w2=abs(p[2]-p[1]); w3=abs(p[3]-p[2])
        w4=abs(p[4]-p[3]); w5=abs(p[5]-p[4])
        if w1==0: return 0.0,0,1
        # Alternation
        total+=1
        ok = (p[1]>p[0] and p[3]>p[2] and p[5]>p[4] and p[2]<p[1] and p[4]<p[3]) if direction==1 else \
             (p[1]<p[0] and p[3]<p[2] and p[5]<p[4] and p[2]>p[1] and p[4]>p[3])
        scores.append(1.0 if ok else 0.0); passed+=int(ok)
        # W2 retrace
        total+=1; r2=w2/w1
        ok = rules["wave2_retrace_min"]<=r2<=rules["wave2_retrace_max"]
        scores.append((1-abs(r2-0.618)/0.618) if ok else 0.0); passed+=int(ok)
        # W3 not shortest
        total+=1; ok=w3>=min(w1,w5)
        scores.append(1.0 if ok else 0.0); passed+=int(ok)
        # W3 extension
        total+=1; r3=w3/w1; ok=r3>=rules["wave3_min_ratio"]
        scores.append(min(r3/1.618,1.0) if ok and r3<=2.618 else (0.8 if ok else 0.0)); passed+=int(ok)
        # W4 no overlap
        total+=1; ok=(p[4]>p[1] if direction==1 else p[4]<p[1])
        scores.append(1.0 if ok else 0.0); passed+=int(ok)
        # W4 retrace
        total+=1; r4=w4/w3
        ok=rules["wave4_retrace_min"]<=r4<=rules["wave4_retrace_max"]
        scores.append((1-abs(r4-0.382)/0.382) if ok else 0.0); passed+=int(ok)
        # W5 min
        total+=1; r5=w5/w1; ok=r5>=rules["wave5_min_ratio"]
        scores.append(min(r5,1.0) if ok else 0.3*r5/rules["wave5_min_ratio"]); passed+=int(ok)
        # Fib bonus
        total+=1
        fb3=abs(w3/w1-1.618)<0.15 or abs(w3/w1-2.618)<0.15
        fb2=any(abs(w2/w1-r)<0.05 for r in [0.382,0.500,0.618])
        b=1.0 if(fb3 and fb2) else(0.7 if(fb3 or fb2) else 0.2)
        scores.append(b); passed+=int(b>0.5)
        return round(sum(scores)/len(scores),4), passed, total

    def _build_impulse(self, pts, p, direction, confidence, rp, rt):
        labels=["1","2","3","4","5"]; waves=[]; prices={}
        for i,lbl in enumerate(labels):
            retrace=abs(p[i+1]-p[i])/max(abs(p[i]-p[max(0,i-1)]),1e-9) if i>0 else 0.0
            waves.append(WaveLabel(number=lbl,start=pts[i],end=pts[i+1],
                direction=1 if p[i+1]>p[i] else -1,
                length=abs(p[i+1]-p[i]),retrace=retrace,fib_valid=True))
            prices[lbl]=p[i]
        prices["5_end"]=p[5]
        cur_idx=min(len(pts)-1,5); cur_lbl=labels[min(cur_idx-1,4)]
        return WaveCount(phase=WavePhase.IMPULSE,waves=waves,
            current_wave=cur_lbl,current_wave_idx=cur_idx,
            confidence=confidence,rules_passed=rp,rules_total=rt,
            signal="LONG" if direction==1 else "SHORT",
            wave_labels_prices=prices,pivots=pts)

    def _try_corrective(self, pivots, df):
        best = WaveCount(phase=WavePhase.CORRECTIVE)
        for start in range(max(0,len(pivots)-6), len(pivots)-3):
            pts=pivots[start:start+4]
            if len(pts)<4: continue
            p=[x.price for x in pts]
            score,rp,rt,ctype=self._score_corrective(p)
            if score>best.confidence:
                best=self._build_corrective(pts,p,score,rp,rt)
                best.corrective_type=ctype
        return best

    def _score_corrective(self, p):
        rules=ELLIOTT_RULES["corrective"]
        wA=abs(p[1]-p[0]); wB=abs(p[2]-p[1]); wC=abs(p[3]-p[2])
        if wA==0: return 0.0,0,1,CorrType.UNKNOWN
        scores=[]; passed=0; total=0
        dirA=1 if p[1]>p[0] else -1; dirC=1 if p[3]>p[2] else -1
        total+=1; ok=dirA==dirC; scores.append(1.0 if ok else 0.0); passed+=int(ok)
        total+=1; rB=wB/wA; ok=rB<=rules["waveB_max_retrace"]
        scores.append((1-abs(rB-0.618)*0.5) if ok else 0.0); passed+=int(ok)
        total+=1; rC=wC/wA; ok=rC>=rules["waveC_min_ratio"]
        scores.append(min(rC/1.0,1.0) if ok else 0.3); passed+=int(ok)
        ctype=CorrType.FLAT if rB>=0.9 else CorrType.ZIGZAG
        return round(sum(scores)/len(scores)*0.9,4), passed, total, ctype

    def _build_corrective(self, pts, p, confidence, rp, rt):
        labels=["A","B","C"]; waves=[]; prices={}
        for i,lbl in enumerate(labels):
            waves.append(WaveLabel(number=lbl,start=pts[i],end=pts[i+1],
                direction=1 if p[i+1]>p[i] else -1,
                length=abs(p[i+1]-p[i]),retrace=0.0,fib_valid=True))
            prices[lbl]=p[i]
        prices["C_end"]=p[3]
        dirC=1 if p[3]<p[2] else -1
        return WaveCount(phase=WavePhase.CORRECTIVE,waves=waves,
            current_wave=labels[-1],current_wave_idx=3,
            confidence=confidence,rules_passed=rp,rules_total=rt,
            signal="LONG" if dirC==1 else "SHORT",
            wave_labels_prices=prices,pivots=pts)

    def _detect_extensions(self, wc):
        p=wc.wave_labels_prices
        if wc.phase!=WavePhase.IMPULSE or len(wc.waves)<5: return
        w1=abs(p.get("2",0)-p.get("1",0)); w3=abs(p.get("4",0)-p.get("3",0))
        w5=abs(p.get("5_end",0)-p.get("5",0)) if "5_end" in p else 0
        if w1==0: return
        if w3/w1>1.618:
            wc.extended_wave="W3"
            for wave in wc.waves:
                if wave.number=="3": wave.extended=True
        elif w5>0 and w5/w1>1.618:
            wc.extended_wave="W5"
        if "5_end" in p and "4" in p and "3" in p:
            direction=1 if p.get("2",0)>p.get("1",0) else -1
            wc.truncated_5th=(p["5_end"]<p.get("4",0)) if direction==1 else (p["5_end"]>p.get("4",0))

    def _detect_diagonal(self, wc):
        p=wc.wave_labels_prices
        if wc.phase!=WavePhase.IMPULSE or len(wc.waves)<3: return
        w1=abs(p.get("2",0)-p.get("1",0)); w3=abs(p.get("4",0)-p.get("3",0))
        w5=abs(p.get("5_end",0)-p.get("5",0)) if "5_end" in p else 0
        if w3>0 and w1>0 and w3<w1:
            wc.diagonal="ending" if (w5>0 and w5<w3) else ("leading" if wc.current_wave=="1" else "")

    def _enrich_fib(self, wc, df):
        if not wc.pivots or len(wc.pivots)<2: return
        ph=[s for s in wc.pivots[-6:] if s.kind=="high"]
        pl=[s for s in wc.pivots[-6:] if s.kind=="low"]
        rh=max(s.price for s in ph) if ph else df["high"].iloc[-30:].max()
        rl=min(s.price for s in pl) if pl else df["low"].iloc[-30:].min()
        wc.fib_levels=Fib.retracement_levels(rh, rl)
        p=wc.wave_labels_prices
        if "1" in p and "2" in p and "3" in p:
            tgts=Fib.wave3_targets(p["1"],p["2"],p["3"])
            vals=sorted(tgts.values(),key=lambda x:abs(x-df["close"].iloc[-1]))
            wc.invalidation_level=p.get("1")
            if len(vals)>=2: wc.projection_1618,wc.projection_2618=vals[0],vals[1]

    def _describe(self, wc):
        dnames={0:"Minor",1:"Intermediate",2:"Primary"}
        deg=dnames.get(int(wc.wave_degree),"")
        c=f"{wc.confidence*100:.0f}%"
        if wc.phase==WavePhase.IMPULSE:
            s=f"{deg} impulse — Wave {wc.current_wave} ({c})"
            if wc.extended_wave: s+=f", {wc.extended_wave} extended"
            if wc.truncated_5th: s+=", truncated 5th"
            if wc.diagonal: s+=f", {wc.diagonal} diagonal"
        elif wc.phase==WavePhase.CORRECTIVE:
            ct={1:"Zigzag",2:"Flat",3:"Triangle"}.get(int(wc.corrective_type),"ABC")
            s=f"{deg} {ct} corrective — Wave {wc.current_wave} ({c})"
        else:
            s=f"Unclear structure ({c})"
        return s