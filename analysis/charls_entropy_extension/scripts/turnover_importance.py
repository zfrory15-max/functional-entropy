from math import comb
import numpy as np

BLOCKS = {
    '基线功能（困难项数＋严重度总分）': ['current_positive','mobility_grade_sum'],
    '年龄': ['age'], '性别': ['sex'], '教育': ['education'],
    '城乡': ['rural'], '慢病数': ['chronic'], '症状熵': ['H'],
    '网络预计更替数': ['expected_turnover'],
}

def decompose(mse,names):
    # MSE for a single evaluation sample or for multiple bootstrap samples.
    n=len(names); full=(1<<n)-1; total=mse[:,0]-mse[:,full]
    assert (total>0).all()
    output=[]
    for index,name in enumerate(names):
        bit=1<<index; rest=full^bit; standalone=mse[:,0]-mse[:,bit]
        marginal=mse[:,rest]-mse[:,full]; average=np.zeros(len(mse))
        for subset in range(1<<n):
            if subset&bit: continue
            weight=1/(n*comb(n-1,subset.bit_count()))
            average+=weight*(mse[:,subset]-mse[:,subset|bit])
        output.append(dict(variable=name,standalone_delta=standalone,drop_delta=marginal,
                           incremental_pct=100*marginal/mse[:,rest],shapley_delta=average,
                           share_pct=100*average/total))
    np.testing.assert_allclose(sum(o['shapley_delta'] for o in output),total,atol=1e-12)
    return output
