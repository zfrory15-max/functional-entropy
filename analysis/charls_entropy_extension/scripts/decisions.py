import numpy as np

def holm(p):
    p=np.asarray(p,float)
    order=np.argsort(p,kind='stable'); out=np.ones(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out
