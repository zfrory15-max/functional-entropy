from functools import lru_cache
from math import comb
import numpy as np

@lru_cache(maxsize=None)
def expected_term(n, count, m=12):
    if count==0: return 0.
    normalizer=comb(n,m)
    return sum(-j/m*np.log(j/m)*comb(count,j)*comb(n-count,m-j)/normalizer
               for j in range(max(1,m-n+count),min(m,count)+1))
