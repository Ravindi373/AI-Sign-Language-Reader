"""Raw: L/R hand coordinates in image-width units, wrist-relative z, 2 masks."""
import itertools
import numpy as np

FINGERS = ((0,1,2,3,4),(0,5,6,7,8),(0,9,10,11,12),(0,13,14,15,16),(0,17,18,19,20))
TIPS = (4,8,12,16,20)
TRIPLES = [tuple(f[i:i+3]) for f in FINGERS for i in range(3)]
EPS = 1e-6

def unit(x):
    return x / max(np.linalg.norm(x), EPS)

def angle(a,b,c):
    u,v = a-b,c-b
    if np.linalg.norm(u)<EPS or np.linalg.norm(v)<EPS:
        return 0.
    return np.arccos(np.clip(np.dot(unit(u),unit(v)),-1,1))/np.pi

def names(kind="advanced"):
    out = [f"{h}_{i}_{a}" for h in ("L","R") for i in range(21) for a in "xyz"] + ["L_present","R_present"]
    if kind in ("advanced","sign"):
        for h in ("L","R"):
            out += [f"{h}_angle_{a}_{b}_{c}" for a,b,c in TRIPLES]
            out += [f"{h}_tip_distance_{a}_{b}" for a,b in itertools.combinations(TIPS,2)]
            out += [f"{h}_palm_normal_{a}" for a in "xyz"]
            out += [f"{h}_wrist_to_middle_{a}" for a in "xyz"]
        out += [f"cross_tip_{a}_{b}_xy" for a in TIPS for b in TIPS]
        out += ["wrist_dx","wrist_dy"]
    if kind == "sign":
        from .rule_based_recognition import geometry_names
        out += geometry_names()
    return out

def frame_features(raw, kind="advanced"):
    raw = np.asarray(raw,dtype=np.float32)
    if raw.shape != (128,) or not np.isfinite(raw).all():
        raise ValueError("Expected finite v2 raw vector of shape (128,)")
    p = raw[:126].reshape(2,21,3).copy()
    mask = raw[126:] > .5
    p[~mask] = 0
    if mask.any():
        center = p[mask,0,:2].mean(axis=0)
        p[mask,:,:2] -= center
        # MediaPipe z origin is per-hand: do not use inter-hand z distances.
        p[mask,:,2] -= p[mask,0,2][:,None]
        scale = max(float(np.linalg.norm(p[mask,:,:2],axis=-1).max()),EPS)
        p[mask] /= scale
    out = list(p.ravel())+list(mask.astype(float))
    if kind in ("advanced","sign"):
        for h in range(2):
            q=p[h]
            if not mask[h]:
                out += [0.] * 31
                continue
            out += [angle(q[a],q[b],q[c]) for a,b,c in TRIPLES]
            out += [np.linalg.norm(q[a]-q[b]) for a,b in itertools.combinations(TIPS,2)]
            out += list(unit(np.cross(q[5]-q[0],q[17]-q[0])))
            out += list(unit(q[9]-q[0]))
        if mask.all():
            out += [np.linalg.norm(p[0,a,:2]-p[1,b,:2]) for a in TIPS for b in TIPS]
            out += list(p[1,0,:2]-p[0,0,:2])
        else:
            out += [0.]*27
    if kind == "sign":
        from .rule_based_recognition import geometry_vector
        out += list(geometry_vector(raw))
    return np.asarray(out,dtype=np.float32)

def sequence_features(raw, kind="advanced"):
    raw=np.asarray(raw,dtype=np.float32)
    base=np.stack([frame_features(r,kind) for r in raw])
    # Preserve global wrist motion that per-frame normalization removes.
    wr=raw[:,:126].reshape(-1,2,21,3)[:,:,0,:2].copy()
    mask=raw[:,126:]>.5
    displacement=np.zeros_like(wr)
    velocity=np.zeros_like(wr)
    for h in range(2):
        idx=np.flatnonzero(mask[:,h])
        if len(idx):
            displacement[idx,h]=wr[idx,h]-wr[idx[0],h]
        valid=mask[1:,h]&mask[:-1,h]
        velocity[1:,h][valid]=np.diff(wr[:,h],axis=0)[valid]
    if kind == "coordinates":
        return base
    delta=np.diff(base,axis=0,prepend=base[:1])
    # Ignore coordinate jumps at detection loss/reacquisition.
    changed=np.any(mask[1:]!=mask[:-1],axis=1)
    delta[1:][changed]=0
    return np.concatenate([base,delta,displacement.reshape(-1,4),velocity.reshape(-1,4)],axis=1).astype(np.float32)
