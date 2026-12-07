import numpy as np
from sklearn.model_selection import GroupShuffleSplit

def load_data(folder, shape, expected):
    X=[]; y=[]; groups=[]
    for path in sorted(folder.glob('*/*/*.npy')):
        label=path.parent.parent.name
        if label not in expected: continue
        arr=np.load(path,allow_pickle=False)
        if arr.shape==shape and np.isfinite(arr).all():
            X.append(arr); y.append(label); groups.append(path.parent.name)
    if set(y)!=set(expected): raise ValueError(f'Missing letters: {set(expected)-set(y)}')
    return np.asarray(X),np.asarray(y),np.asarray(groups)

def split(X,y,groups):
    if len(set(groups))<2: raise ValueError('Collect data from multiple participants')
    for a,b in GroupShuffleSplit(n_splits=30,test_size=.2,random_state=42).split(X,y,groups):
        if set(y[a])==set(y[b])==set(y): return a,b
    raise ValueError('Could not split participants with all classes in both sets')
