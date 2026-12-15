import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from . import config as c

def load_data(name, mode, profile):
    root=c.data_dir(name,mode)
    c.dataset_schema(root)
    expected=set(profile[mode])
    shape=(c.RAW_SIZE,) if mode=="static" else (c.SEQUENCE_LENGTH,c.RAW_SIZE)
    X=[]; y=[]; groups=[]
    for path in sorted(root.glob("*/*/*.npy")):
        label=path.parent.parent.name
        if label not in expected|{c.UNKNOWN}: continue
        try: raw=np.load(path,allow_pickle=False)
        except (ValueError,OSError): print("Skipping unreadable",path); continue
        if raw.shape!=shape or not np.isfinite(raw).all(): print("Skipping invalid",path); continue
        if not np.isin(raw[...,126:],[0,1]).all(): continue
        X.append(raw); y.append(label); groups.append(path.parent.name.upper())
    missing=expected-set(y)
    if missing: raise ValueError(f"Missing classes: {sorted(missing)}")
    if len(set(y))<2: raise ValueError("Need at least two classes")
    print("Total:",len(X),"Participants:",sorted(set(groups)))
    for label in sorted(set(y)):
        print(label, {g:sum(a==label and b==g for a,b in zip(y,groups)) for g in sorted(set(groups))})
    if c.UNKNOWN not in y: print("WARNING: UNKNOWN not collected; arbitrary signs may be classified as letters.")
    return np.asarray(X,np.float32),np.asarray(y),np.asarray(groups)

def split(y,g,demo=False):
    idx=np.arange(len(y)); classes=set(y)
    def covers(a,b): return set(y[a])==classes and set(y[b])==classes
    if len(set(g))>=3:
        outer=GroupShuffleSplit(n_splits=100,test_size=.2,random_state=42)
        for pool,test in outer.split(idx,y,g):
            if not covers(pool,test): continue
            inner=GroupShuffleSplit(n_splits=50,test_size=.25,random_state=43)
            for a,b in inner.split(pool,y[pool],g[pool]):
                train,val=pool[a],pool[b]
                if covers(train,val):
                    return train,val,test,"participant-disjoint"
    if not demo:
        raise ValueError("Need a participant-disjoint train/validation/test split with all classes. Collect every class from at least three people, including UNKNOWN if used. For a preliminary experiment only, add --demo.")
    if len(set(g))>=2:
        for pool,test in GroupShuffleSplit(n_splits=100,test_size=.2,random_state=42).split(idx,y,g):
            if not covers(pool,test): continue
            try: train,val=train_test_split(pool,test_size=.2,stratify=y[pool],random_state=43)
            except ValueError: continue
            if covers(train,val):
                return train,val,test,"participant-disjoint test; sample-based validation (DEMO)"
    # Do not silently call this participant-independent.
    pool,test=train_test_split(idx,test_size=.2,stratify=y,random_state=42)
    train,val=train_test_split(pool,test_size=.25,stratify=y[pool],random_state=43)
    if not covers(train,val) or not covers(train,test):
        raise ValueError("Too few samples to represent every class in all splits.")
    return train,val,test,"sample-based split (DEMO; possible leakage)"
