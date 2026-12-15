"""Geometry features and bounded soft rule evidence for the supplied A–Z hints.

Distances across hands use only image XY (MediaPipe depth origins differ).
Rules are mirrored for either dominant hand; no inferred physical contact.
"""
import numpy as np
from functools import lru_cache
from . import config as c
from .gesture_rules import VOWEL_TIP

EPS = 1e-6
FINGERS = ((1,2,3,4),(5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20))
TIPS = (4,8,12,16,20)
FINGER_NAMES = ("thumb","index","middle","ring","little")

def norm(x):
    return float(np.linalg.norm(x))

def unit(x):
    return x/max(norm(x),EPS)

def clip(x):
    return float(np.clip(x,0,1))

def cosine(u,v):
    return float(np.clip(np.dot(unit(u),unit(v)),-1,1))

def extension(q, chain):
    a,b,d,e=q[list(chain)]
    # Straight proximal and distal joints. Smooth proxy, not a binary state.
    return clip((2+cosine(b-a,d-b)+cosine(d-b,e-d))/4)

def point_segment(p,a,b):
    t=clip(np.dot(p-a,b-a)/max(float(np.dot(b-a,b-a)),EPS))
    return norm(p-a-t*(b-a))

def segment_cross(a,b,d,e):
    # True XY crossing plus proximity for near misses.
    def cross(u,v): return float(u[0]*v[1]-u[1]*v[0])
    u=b-a; v=e-d; den=cross(u,v)
    if abs(den)>EPS:
        t=cross(d-a,v)/den; s=cross(d-a,u)/den
        if 0<=t<=1 and 0<=s<=1: return 1.
    gap=min(point_segment(a,d,e),point_segment(b,d,e),
            point_segment(d,a,b),point_segment(e,a,b))
    return float(np.exp(-gap/0.18))

@lru_cache(maxsize=1)
def _geometry_names():
    out=[]
    for h in ("L","R"):
        out += [f"{h}_extension_{f}" for f in FINGER_NAMES]
        out += [f"{h}_palm_facing_abs_z", f"{h}_palm_signed_z",
                f"{h}_palm_vertical", f"{h}_index_vertical",
                f"{h}_thumb_index_gap", f"{h}_index_middle_gap",
                f"{h}_middle_ring_gap", f"{h}_ring_little_gap"]
    for a,b in (("L","R"),("R","L")):
        out += [f"{b}_index_to_{a}_tip_{t}" for t in TIPS]
        out += [f"{b}_{f}_to_{a}_palm_center" for f in FINGER_NAMES]
        out += [f"{b}_index_to_{a}_outer_edge",
                f"{b}_index_to_{a}_thumb_base",
                f"{b}_index_to_{a}_thumb_web",
                f"{b}_index_to_{a}_index_axis",
                f"{b}_index_to_{a}_thumb_index_circle",
                f"{b}_wrist_above_{a}_wrist",
                f"{b}_palm_to_{a}_palm",
                f"{b}_index_cross_{a}_index",
                f"{b}_middle_cross_{a}_middle",
                f"{b}_little_to_{a}_little",
                f"{b}_cross_hand_finger_interleave",
                f"{b}_index_to_{a}_palm_u",
                f"{b}_index_to_{a}_palm_v"]
    return tuple(out)

def geometry_names():
    return list(_geometry_names())

def geometry(raw):
    raw=np.asarray(raw,dtype=np.float32)
    if raw.shape!=(128,) or not np.isfinite(raw).all():
        raise ValueError("Expected finite 128-value V2 raw landmarks")
    q=raw[:126].reshape(2,21,3).copy()
    present=raw[126:]>.5
    # Palm size in 3D per hand gives a more stable reference in side view.
    scales=np.array([max(norm(p[9]-p[0]),norm(p[17]-p[5]),EPS) for p in q])
    # Keep between-hand XY in shared coordinates, scaled by receiving hand.
    out={}
    for i,h in enumerate(("L","R")):
        p=(q[i]-q[i,0])/scales[i] if present[i] else np.zeros((21,3))
        n=unit(np.cross(p[5]-p[0],p[17]-p[0]))
        vals=[extension(p,k) for k in FINGERS] if present[i] else [0.]*5
        vals += [abs(float(n[2])),float(n[2]),abs(float(unit(p[9]-p[0])[1])),
                 abs(float(unit(p[8]-p[5])[1]))]
        vals += [norm(p[a]-p[b]) for a,b in zip(TIPS,TIPS[1:])]
        out.update(zip(_geometry_names()[13*i:13*(i+1)],vals))
    # Assemble pair fields explicitly; feature names are ordered separately.
    for i,j in ((0,1),(1,0)):
        a,b=("L","R")[i],("L","R")[j]
        keys=[f"{b}_index_to_{a}_tip_{t}" for t in TIPS]
        keys += [f"{b}_{f}_to_{a}_palm_center" for f in FINGER_NAMES]
        keys += [f"{b}_{s}" for s in (
            f"index_to_{a}_outer_edge",f"index_to_{a}_thumb_base",
            f"index_to_{a}_thumb_web",f"index_to_{a}_index_axis",
            f"index_to_{a}_thumb_index_circle",f"wrist_above_{a}_wrist",
            f"palm_to_{a}_palm",f"index_cross_{a}_index",
            f"middle_cross_{a}_middle",f"little_to_{a}_little",
            f"cross_hand_finger_interleave",f"index_to_{a}_palm_u",f"index_to_{a}_palm_v")]
        if not present.all():
            out.update(zip(keys,[0.]*len(keys))); continue
        # Shared origin at receiving wrist and shared (receiver) scale.
        p=(q[i,:,:2]-q[i,0,:2])/scales[i]
        r=(q[j,:,:2]-q[i,0,:2])/scales[i]
        center=p[[0,5,9,13,17]].mean(axis=0)
        rc=r[[0,5,9,13,17]].mean(axis=0)
        tip=r[8]; web=(p[2]+p[5])/2
        vals=[norm(tip-p[t]) for t in TIPS]+[norm(r[t]-center) for t in TIPS]
        vals += [point_segment(tip,p[0],p[17]),norm(tip-p[1]),norm(tip-web),
                 point_segment(tip,p[5],p[8]),norm(tip-(p[4]+p[8])/2),
                 float(p[0,1]-r[0,1]),norm(rc-center),
                 segment_cross(p[5],p[8],r[5],r[8]),
                 segment_cross(p[9],p[12],r[9],r[12]),norm(p[20]-r[20])]
        cross=[segment_cross(p[x],p[x+3],r[y],r[y+3]) for x in (5,9,13,17) for y in (5,9,13,17)]
        vals += [float(np.mean(cross)),float(np.dot(tip-center,unit(p[5]-p[17]))),
                 float(np.dot(tip-center,unit(p[9]-p[0])))]
        out.update(zip(keys,vals))
    return out,present

def geometry_vector(raw):
    values,_=geometry(raw)
    return np.asarray([values[k] for k in _geometry_names()],dtype=np.float32)

def near(x,scale=None):
    scale=c.RULE_CONTACT_SCALE if scale is None else scale
    return float(np.exp(-max(float(x),0)/max(scale,EPS)))

def far(x,scale=.45):
    return 1-near(x,scale)

def mean(*a): return float(np.mean(a))

def directional_rules(g,a,b):
    # a is receiver/non-dominant, b is active/dominant.
    def e(h,f): return g[f"{h}_extension_{f}"]
    def open4(h): return mean(*(e(h,f) for f in FINGER_NAMES[1:]))
    def folded(h): return 1-open4(h)
    def index_only(h): return mean(e(h,"index"),*(1-e(h,f) for f in FINGER_NAMES[2:]))
    def side(h): return 1-g[f"{h}_palm_facing_abs_z"]
    def face(h): return g[f"{h}_palm_facing_abs_z"]
    def circ(h): return mean(near(g[f"{h}_thumb_index_gap"],.28),1-e(h,"index"))
    def d(s): return g[f"{b}_{s}"]
    def palm(f): return near(d(f"{f}_to_{a}_palm_center"),.45)
    def contact_tip(t): return near(d(f"index_to_{a}_tip_{t}"))
    # Contrast correct contact with nearest rival tip; avoids all vowels scoring high.
    vowels={}
    for letter,t in VOWEL_TIP.items():
        dist=d(f"index_to_{a}_tip_{t}")
        other=min(d(f"index_to_{a}_tip_{x}") for x in TIPS if x!=t)
        distinctive=clip(.5+(other-dist)/.55)
        vowels[letter]=mean(contact_tip(t),contact_tip(t),distinctive,open4(a),e(b,"index"))
    join=near(g[f"{b}_index_middle_gap"],.38)
    separated=far(g[f"{b}_index_middle_gap"],.38)
    pcontact=near(d(f"palm_to_{a}_palm"),.60)
    flat_horizontal=1-g[f"{b}_palm_vertical"]
    left_vertical=g[f"{a}_index_vertical"]
    bent=1-e(b,"index")
    rules=dict(vowels)
    rules.update({
        "B":mean(circ(a),circ(b),pcontact),
        "D":mean(left_vertical,e(a,"index"),near(d(f"index_to_{a}_index_axis"),.35),mean(1-e(b,"middle"),1-e(b,"ring")),side(a)),
        "F":mean(e(a,"index"),e(a,"middle"),e(b,"index"),e(b,"middle"),d(f"index_cross_{a}_index"),d(f"middle_cross_{a}_middle")),
        "G":mean(folded(a),folded(b),pcontact,clip(.5+d(f"wrist_above_{a}_wrist")),side(a)),
        "H":mean(open4(a),open4(b),flat_horizontal,pcontact,face(a)),
        "J":mean(open4(a),e(b,"index"),near(d(f"index_to_{a}_thumb_base"),.40),face(a)),
        "K":mean(left_vertical,e(a,"index"),bent,near(d(f"index_to_{a}_index_axis"),.30)),
        "L":mean(index_only(b),palm("index"),palm("index"),open4(a)),
        "M":mean(e(b,"index"),e(b,"middle"),e(b,"ring"),1-e(b,"little"),palm("index"),palm("middle"),palm("ring")),
        "N":mean(e(b,"index"),e(b,"middle"),1-e(b,"ring"),1-e(b,"little"),join,join,palm("index"),palm("middle")),
        "P":mean(left_vertical,e(a,"index"),circ(b),contact_tip(8)),
        "Q":mean(circ(a),e(b,"index"),near(d(f"index_to_{a}_thumb_index_circle"),.32)),
        "R":mean(bent,bent,1-e(b,"middle"),palm("index"),open4(a)),
        "S":mean(near(d(f"little_to_{a}_little"),.30),1-e(a,"little"),1-e(b,"little"),pcontact),
        "T":mean(index_only(b),near(d(f"index_to_{a}_outer_edge"),.28),near(d(f"index_to_{a}_outer_edge"),.28),open4(a)),
        "V":mean(e(b,"index"),e(b,"middle"),1-e(b,"ring"),1-e(b,"little"),separated,separated,palm("index"),palm("middle")),
        "W":mean(open4(a),open4(b),pcontact,d("cross_hand_finger_interleave")*2),
        "X":mean(index_only(a),index_only(b),d(f"index_cross_{a}_index"),d(f"index_cross_{a}_index")),
        "Y":mean(far(g[f"{a}_thumb_index_gap"],.45),e(b,"index"),near(d(f"index_to_{a}_thumb_web"),.30)),
        "Z":mean(open4(a),g[f"{a}_palm_vertical"],flat_horizontal,pcontact,side(a))
    })
    return rules

def rule_scores(raw,classes,mode="static"):
    if mode=="dynamic":
        seq=np.asarray(raw)
        # Pose evidence across the recording only. TCN models time/motion.
        scores=np.stack([rule_scores(r,classes,"static") for r in seq])
        return np.quantile(scores,.75,axis=0).astype(np.float32)
    g,present=geometry(raw)
    scores={}
    if present.sum()==1:
        h="L" if present[0] else "R"
        # C requires a curved index/thumb gap, not a pinched circle.
        gap=g[f"{h}_thumb_index_gap"]
        scores["C"]=mean(1-g[f"{h}_extension_index"],
                         near(abs(gap-.65),.45),
                         *(1-g[f"{h}_extension_{f}"] for f in ("middle","ring","little")))
    elif present.all():
        lr=directional_rules(g,"L","R")
        rl=directional_rules(g,"R","L")
        # Evaluate dominance consistently across the entire rule for each letter.
        scores={k:max(lr[k],rl[k]) for k in lr}
    # UNKNOWN and non-reference labels remain neutral.
    return np.asarray([clip(scores.get(k,.5)) for k in classes],np.float32)

def fuse(probabilities,evidence,classes,weight):
    """Bounded re-ranking of plausible AI labels; UNKNOWN winner is preserved."""
    p=np.asarray(probabilities,dtype=np.float64)
    e=np.asarray(evidence,dtype=np.float64)
    if p.shape!=e.shape or p.ndim!=1 or len(p)!=len(classes):
        raise ValueError("Mismatched model and rule scores")
    if weight<=0 or classes[int(p.argmax())]==c.UNKNOWN:
        return p.copy()
    eligible=(p>=c.RULE_MIN_AI)&((p.max()-p)<=c.RULE_MAX_AI_GAP)
    eligible &= np.array([k!=c.UNKNOWN for k in classes])
    # Redistribute only eligible probability mass; leave UNKNOWN and weak
    # candidates untouched. A rule cannot promote an ineligible AI label.
    if eligible.sum()<2:
        return p.copy()
    adjusted=p.copy()
    adjusted[eligible]*=np.exp(weight*np.clip(e[eligible]-.5,-.5,.5))
    adjusted[eligible]*=p[eligible].sum()/adjusted[eligible].sum()
    winner=int(adjusted.argmax())
    if not eligible[winner] and classes[winner]!=c.UNKNOWN:
        return p.copy()
    return adjusted


def choose_weight(probs,evidence,classes,y):
    from sklearn.metrics import f1_score
    labels=np.asarray(classes)
    best=0.; best_score=-1.
    for w in c.RULE_WEIGHT_GRID:
        pred=labels[np.asarray([fuse(p,r,classes,w).argmax() for p,r in zip(probs,evidence)])]
        score=f1_score(y,pred,labels=classes,average="macro",zero_division=0)
        if score>best_score+1e-9: best=float(w); best_score=float(score)
    return best,best_score
