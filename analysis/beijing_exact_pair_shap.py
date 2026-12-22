"""Memory-bounded exact path-dependent TreeSHAP pair and diagonal effects.

The conditional path recursion is adapted from the SHAP project's illustrative
Python TreeSHAP implementation, by Scott Lundberg and contributors (MIT):
https://github.com/shap/shap/blob/master/shap/explainers/pytree.py
https://github.com/shap/shap/blob/master/LICENSE

For two distinct features i,j, pair_2phi is the SUM of both symmetric
off-diagonal cells, i.e. phi_j(condition i ON)-phi_j(condition i OFF).
The two diagonals subtract each exact off-diagonal row sum from ordinary SHAP.
No N x (M+1) x (M+1) tensor is allocated. No approximation or background
subsampling is introduced. Only numerical, scalar reg:squarederror gbtree
models are accepted; unsupported models are rejected explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import sys
import time

_ROOT = Path(__file__).resolve().parents[1]
_LIBS = _ROOT / '.beijing_model_libs'
if _LIBS.is_dir() and str(_LIBS) not in sys.path:
    sys.path.insert(0, str(_LIBS))

import numpy as np
try:
    from numba import njit, prange, set_num_threads
    _HAVE_NUMBA = True
except ImportError:
    # The default native (CPU/CUDA) backend needs only XGBoost and NumPy.
    _HAVE_NUMBA = False
    def njit(*args,**kwargs):
        return lambda function:function
    prange = range
    def set_num_threads(count):
        raise ImportError('Numba is required only for backend="conditional"')


def _matrix_values(X,model):
    if hasattr(X,'columns') and model.feature_names is not None:
        missing=[name for name in model.feature_names if name not in X.columns]
        if missing:raise ValueError('Missing model features: '+str(missing))
        X=X.loc[:,model.feature_names].to_numpy()
    values=np.ascontiguousarray(X,dtype=np.float32)
    if values.ndim!=2 or values.shape[1]!=model.n_features:
        raise ValueError('Unexpected feature matrix shape')
    return values


@njit(cache=False, inline='always')
def _extend(fi, zf, of, pw, depth, zero, one, feature):
    fi[depth] = feature
    zf[depth] = zero
    of[depth] = one
    pw[depth] = 1.0 if depth == 0 else 0.0
    for k in range(depth - 1, -1, -1):
        pw[k+1] += one * pw[k] * (k+1.0)/(depth+1.0)
        pw[k] = zero * pw[k] * (depth-k)/(depth+1.0)


@njit(cache=False, inline='always')
def _unwind(fi, zf, of, pw, depth, index):
    one, zero = of[index], zf[index]
    next_one = pw[depth]
    for k in range(depth-1, -1, -1):
        if one != 0.0:
            old = pw[k]
            pw[k] = next_one*(depth+1.0)/((k+1.0)*one)
            next_one = old-pw[k]*zero*(depth-k)/(depth+1.0)
        else:
            pw[k] = pw[k]*(depth+1.0)/(zero*(depth-k))
    for k in range(index, depth):
        fi[k], zf[k], of[k] = fi[k+1], zf[k+1], of[k+1]


@njit(cache=False, inline='always')
def _unwound_sum(zf, of, pw, depth, index):
    one, zero = of[index], zf[index]
    next_one, total = pw[depth], 0.0
    for k in range(depth-1, -1, -1):
        if one != 0.0:
            portion = next_one*(depth+1.0)/((k+1.0)*one)
            total += portion
            next_one = pw[k]-portion*zero*(depth-k)/(depth+1.0)
        else:
            total += (pw[k]/zero)/((depth-k)/(depth+1.0))
    return total


@njit(cache=False, nogil=True)
def _conditional(left, right, default, feature, threshold, leaf_value, cover,
                 x, node, depth, parent_fi, parent_zf, parent_of, parent_pw,
                 parent_zero, parent_one, parent_feature,
                 condition, condition_feature, fraction, target_feature):
    if fraction == 0.0:
        return 0.0, 0.0

    # The triangular path workspace is the same allocation-saving layout used
    # by SHAP's reference recursion. Child prefixes cannot overwrite parents.
    fi = parent_fi[depth+1:]
    zf = parent_zf[depth+1:]
    of = parent_of[depth+1:]
    pw = parent_pw[depth+1:]
    fi[:depth+1] = parent_fi[:depth+1]
    zf[:depth+1] = parent_zf[:depth+1]
    of[:depth+1] = parent_of[:depth+1]
    pw[:depth+1] = parent_pw[:depth+1]
    if condition == 0 or condition_feature != parent_feature:
        _extend(fi,zf,of,pw,depth,parent_zero,parent_one,parent_feature)

    if right[node] == -1:
        target, total = 0.0, 0.0
        for k in range(1,depth+1):
            value = _unwound_sum(zf,of,pw,depth,k)*(of[k]-zf[k])*leaf_value[node]*fraction
            total += value
            if fi[k] == target_feature:
                target += value
        return target,total

    split = feature[node]
    if np.isnan(x[split]):
        hot = default[node]
    elif x[split] < threshold[node]:
        hot = left[node]
    else:
        hot = right[node]
    cold = right[node] if hot == left[node] else left[node]
    hot_zero, cold_zero = cover[hot]/cover[node],cover[cold]/cover[node]
    incoming_zero, incoming_one = 1.0,1.0
    path_index = 0
    while path_index <= depth and fi[path_index] != split:
        path_index += 1
    if path_index != depth+1:
        incoming_zero,incoming_one = zf[path_index],of[path_index]
        _unwind(fi,zf,of,pw,depth,path_index)
        depth -= 1

    hot_fraction,cold_fraction = fraction,fraction
    if condition > 0 and split == condition_feature:
        cold_fraction = 0.0
        depth -= 1
    elif condition < 0 and split == condition_feature:
        hot_fraction *= hot_zero
        cold_fraction *= cold_zero
        depth -= 1

    a,b = _conditional(left,right,default,feature,threshold,leaf_value,cover,
        x,hot,depth+1,fi,zf,of,pw,hot_zero*incoming_zero,incoming_one,split,
        condition,condition_feature,hot_fraction,target_feature)
    c,d = _conditional(left,right,default,feature,threshold,leaf_value,cover,
        x,cold,depth+1,fi,zf,of,pw,cold_zero*incoming_zero,0.0,split,
        condition,condition_feature,cold_fraction,target_feature)
    return a+c,b+d


@njit(cache=False, parallel=True, nogil=True)
def _rows(left,right,default,feature,threshold,leaf_value,cover,roots,
          eligible_i,eligible_j,X,i,j,workspace_size):
    # Columns: i-conditioned pair2, j-conditioned pair2, offdiag row-i sum,
    # offdiag row-j sum. The reverse pair is retained for symmetry QA.
    out = np.zeros((len(X),4),dtype=np.float64)
    for row in prange(len(X)):
        fi = np.zeros(workspace_size,dtype=np.int32)
        zf = np.zeros(workspace_size,dtype=np.float64)
        of = np.zeros(workspace_size,dtype=np.float64)
        pw = np.zeros(workspace_size,dtype=np.float64)
        pair_i,pair_j,sum_i,sum_j = 0.0,0.0,0.0,0.0
        for t in range(len(roots)):
            root=roots[t]
            if eligible_i[t]:
                on,son=_conditional(left,right,default,feature,threshold,leaf_value,cover,
                    X[row],root,0,fi,zf,of,pw,1.0,1.0,-1,1,i,1.0,j)
                off,soff=_conditional(left,right,default,feature,threshold,leaf_value,cover,
                    X[row],root,0,fi,zf,of,pw,1.0,1.0,-1,-1,i,1.0,j)
                pair_i += on-off
                sum_i += (son-soff)*0.5
            if eligible_j[t]:
                on,son=_conditional(left,right,default,feature,threshold,leaf_value,cover,
                    X[row],root,0,fi,zf,of,pw,1.0,1.0,-1,1,j,1.0,i)
                off,soff=_conditional(left,right,default,feature,threshold,leaf_value,cover,
                    X[row],root,0,fi,zf,of,pw,1.0,1.0,-1,-1,j,1.0,i)
                pair_j += on-off
                sum_j += (son-soff)*0.5
        out[row,0],out[row,1],out[row,2],out[row,3]=pair_i,pair_j,sum_i,sum_j
    return out


@dataclass
class ExactPairModel:
    left: np.ndarray
    right: np.ndarray
    default: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    leaf_value: np.ndarray
    cover: np.ndarray
    roots: np.ndarray
    unique_features: list
    max_depth: int
    n_features: int
    feature_names: list | None
    base_score: float

    @classmethod
    def from_booster(cls,booster):
        model=json.loads(booster.save_raw(raw_format='json'))['learner']
        params=model['learner_model_param']
        if model['objective']['name']!='reg:squarederror':
            raise ValueError('Only scalar reg:squarederror is verified by this helper')
        if int(params.get('num_target','1'))!=1 or int(params.get('num_class','0'))!=0:
            raise ValueError('Only a single scalar output is supported')
        gradient=model['gradient_booster']
        if gradient['name']!='gbtree':
            raise ValueError('Only gbtree is supported; DART weights are not assumed')
        content=gradient['model']
        if any(int(k)!=0 for k in content['tree_info']):
            raise ValueError('Unexpected multiple-output tree groups')
        tree_data=content['trees']
        arrays={k:[] for k in ['left','right','default','feature','threshold','leaf_value','cover']}
        roots,sets,offset,max_depth=[],[],0,0
        for tree in tree_data:
            left=np.asarray(tree['left_children'],dtype=np.int32)
            right=np.asarray(tree['right_children'],dtype=np.int32)
            split=np.asarray(tree['split_indices'],dtype=np.int32)
            is_internal=left>=0
            if any(int(s)!=0 for s in tree.get('split_type',[])):
                raise ValueError('Categorical tree splits are not supported')
            values=np.asarray(tree['split_conditions'],dtype=np.float32).astype(np.float64)
            hessian=np.asarray(tree['sum_hessian'],dtype=np.float32).astype(np.float64)
            if not np.all(hessian>0):
                raise ValueError('This verified recursion requires strictly positive tree-node cover')
            default=np.where(np.asarray(tree['default_left'],dtype=bool),left,right)
            stack=[(0,0)]
            while stack:
                node,depth=stack.pop();max_depth=max(max_depth,depth)
                if left[node]>=0:
                    stack.extend([(int(left[node]),depth+1),(int(right[node]),depth+1)])
            roots.append(offset)
            sets.append(set(split[is_internal].tolist()))
            arrays['left'].append(np.where(left>=0,left+offset,-1))
            arrays['right'].append(np.where(right>=0,right+offset,-1))
            arrays['default'].append(np.where(default>=0,default+offset,-1))
            arrays['feature'].append(np.where(is_internal,split,-1))
            arrays['threshold'].append(values)
            arrays['leaf_value'].append(np.where(is_internal,0,values))
            arrays['cover'].append(hessian)
            offset += len(left)
        kwargs={key:np.concatenate(val) for key,val in arrays.items()}
        base=json.loads(params['base_score'])
        if isinstance(base,list):base=base[0]
        return cls(**kwargs,roots=np.asarray(roots,dtype=np.int32),unique_features=sets,
                   max_depth=max_depth,n_features=int(params['num_feature']),
                   feature_names=booster.feature_names,base_score=float(base))

    def resolve_feature(self,value):
        if isinstance(value,str):
            if self.feature_names is None:raise ValueError('Booster has no feature names')
            return self.feature_names.index(value)
        value=int(value)
        if not 0<=value<self.n_features:raise IndexError(value)
        return value

    def conditional_pair_and_rows(self,X,feature_i,feature_j,n_jobs=4):
        i,j=self.resolve_feature(feature_i),self.resolve_feature(feature_j)
        if i==j:raise ValueError('The pair must contain two distinct features')
        if not _HAVE_NUMBA:raise ImportError('Numba is required for the conditional backend')
        X=_matrix_values(X,self)
        eligible_i=np.asarray([i in s and len(s)>1 for s in self.unique_features],dtype=bool)
        eligible_j=np.asarray([j in s and len(s)>1 for s in self.unique_features],dtype=bool)
        set_num_threads(int(n_jobs))
        cap=self.max_depth+3
        return _rows(self.left,self.right,self.default,self.feature,self.threshold,
            self.leaf_value,self.cover,self.roots,eligible_i,eligible_j,X,i,j,cap*(cap+1)//2)


def conditional_exact_pair_shap(booster,X,feature_i,feature_j,*,ordinary=None,n_jobs=4,
                    ordinary_batch_rows=1024,iteration_range=(0,0)):
    """Return exact pair2Phi and two diagonal main effects for all supplied rows.

    ``ordinary`` may be an N×2 array ordered [i,j] or an N×(M+1) complete
    native-contribution array. If omitted, official XGBoost ordinary
    contributions are evaluated in bounded batches. The last expected-value
    contribution (including base_score) is never an interacting player.
    """
    if iteration_range!=(0,0):
        begin,end=iteration_range
        booster=booster[begin:end]
    parsed=ExactPairModel.from_booster(booster)
    i,j=parsed.resolve_feature(feature_i),parsed.resolve_feature(feature_j)
    values=_matrix_values(X,parsed)
    tic=time.perf_counter()
    effects=parsed.conditional_pair_and_rows(values,i,j,n_jobs=n_jobs)
    if ordinary is None:
        import xgboost as xgb
        selected=[]
        for start in range(0,len(values),int(ordinary_batch_rows)):
            matrix=xgb.DMatrix(values[start:start+ordinary_batch_rows],feature_names=parsed.feature_names,nthread=n_jobs)
            contribution=booster.predict(matrix,pred_contribs=True,approx_contribs=False,strict_shape=False)
            selected.append(contribution[:,[i,j]])
        ordinary=np.concatenate(selected,axis=0) if selected else np.empty((0,2))
    else:
        ordinary=np.asarray(ordinary)
        if ordinary.shape==(len(values),parsed.n_features+1):ordinary=ordinary[:,[i,j]]
        if ordinary.shape!=(len(values),2):raise ValueError('ordinary must be N×2 or N×(M+1)')
    return {'pair_2phi':effects[:,0], 'pair_2phi_reverse':effects[:,1],
            'main_i':ordinary[:,0].astype(float)-effects[:,2],
            'main_j':ordinary[:,1].astype(float)-effects[:,3],
            'offdiag_row_sum_i':effects[:,2], 'offdiag_row_sum_j':effects[:,3],
            'ordinary_i':ordinary[:,0], 'ordinary_j':ordinary[:,1],
            'metadata':{'feature_i':i,'feature_j':j,'n_rows':len(values),
                'n_features':parsed.n_features,'n_trees':len(parsed.roots),
                'max_tree_depth':parsed.max_depth,'base_score_bias_only':parsed.base_score,
                'max_pair_symmetry_error':float(np.max(np.abs(effects[:,0]-effects[:,1]))) if len(values) else 0,
                'seconds':time.perf_counter()-tic,
                'algorithm':'exact conditional-on/off path-dependent TreeSHAP; no full interaction tensor'}}


def native_exact_pair_shap(booster,X,feature_i,feature_j,*,ordinary=None,n_jobs=4,
                          batch_rows=128,iteration_range=(0,0),device=None):
    """Stream official XGBoost interaction matrices in bounded small batches.

    Only the selected pair, two diagonals and row sums survive each batch.
    Thus the largest interaction allocation is batch_rows*(M+1)^2 float32,
    not len(X)*(M+1)^2. This route requires no custom SHAP mathematics.
    """
    import xgboost as xgb
    if device is not None:
        booster=booster.copy()
        booster.set_param({'device':device})
    if iteration_range!=(0,0):
        begin,end=iteration_range
        booster=booster[begin:end]
    parsed=ExactPairModel.from_booster(booster)
    i,j=parsed.resolve_feature(feature_i),parsed.resolve_feature(feature_j)
    if i==j:raise ValueError('The pair must contain two distinct features')
    values=_matrix_values(X,parsed)
    if int(batch_rows)<1:raise ValueError('batch_rows must be positive')
    booster.set_param({'nthread':int(n_jobs)})
    actual_device=json.loads(booster.save_config())['learner']['generic_param']['device']
    if device is not None and str(device).startswith('cuda') and not actual_device.startswith('cuda'):
        raise RuntimeError('CUDA explanation was requested but XGBoost configured '+actual_device)
    n=len(values)
    output={name:np.empty(n,dtype=float) for name in ['pair_2phi','pair_2phi_reverse',
        'main_i','main_j','offdiag_row_sum_i','offdiag_row_sum_j','ordinary_i','ordinary_j']}
    largest=0
    symmetry_error=0.0
    additivity_error=0.0
    supplied_error=0.0
    if ordinary is not None:
        ordinary=np.asarray(ordinary)
        if ordinary.shape==(n,parsed.n_features+1):ordinary=ordinary[:,[i,j]]
        if ordinary.shape!=(n,2):raise ValueError('ordinary must be N×2 or N×(M+1)')
    tic=time.perf_counter()
    for start in range(0,n,int(batch_rows)):
        stop=min(n,start+int(batch_rows))
        dm=xgb.DMatrix(values[start:stop],feature_names=parsed.feature_names,nthread=n_jobs)
        tensor=booster.predict(dm,pred_interactions=True,approx_contribs=False,strict_shape=False)
        if tensor.shape!=(stop-start,parsed.n_features+1,parsed.n_features+1):
            raise ValueError('Unexpected native interaction shape')
        largest=max(largest,int(tensor.nbytes))
        row_i=tensor[:,i,:].sum(axis=1,dtype=np.float64)
        row_j=tensor[:,j,:].sum(axis=1,dtype=np.float64)
        output['pair_2phi'][start:stop]=tensor[:,i,j].astype(float)+tensor[:,j,i].astype(float)
        output['pair_2phi_reverse'][start:stop]=2*tensor[:,j,i].astype(float)
        output['main_i'][start:stop]=tensor[:,i,i]
        output['main_j'][start:stop]=tensor[:,j,j]
        output['ordinary_i'][start:stop]=row_i
        output['ordinary_j'][start:stop]=row_j
        output['offdiag_row_sum_i'][start:stop]=row_i-tensor[:,i,i]
        output['offdiag_row_sum_j'][start:stop]=row_j-tensor[:,j,j]
        symmetry_error=max(symmetry_error,float(np.max(np.abs(tensor[:,i,j]-tensor[:,j,i]))))
        total=tensor.sum(axis=(1,2),dtype=np.float64)
        margin=booster.predict(dm,output_margin=True)
        additivity_error=max(additivity_error,float(np.max(np.abs(total-margin))))
        if ordinary is not None:
            supplied_error=max(supplied_error,float(np.max(np.abs(np.c_[row_i,row_j]-ordinary[start:stop]))))
        del tensor,dm
    output['metadata']={'feature_i':i,'feature_j':j,'n_rows':n,'n_features':parsed.n_features,
        'n_trees':len(parsed.roots),'max_tree_depth':parsed.max_depth,
        'base_score_bias_only':parsed.base_score,'batch_rows':int(batch_rows),'device':actual_device,
        'largest_interaction_tensor_bytes':largest,'whole_N_tensor_allocated':False,
        'max_pair_symmetry_error':symmetry_error,'max_native_additivity_error':additivity_error,
        'max_supplied_ordinary_error':supplied_error,'seconds':time.perf_counter()-tic,
        'algorithm':'official XGBoost exact pred_interactions, streamed small batches; pair/diagonals retained'}
    return output


def exact_pair_shap(booster,X,feature_i,feature_j,*,backend='native',ordinary=None,
                    n_jobs=4,batch_rows=128,ordinary_batch_rows=1024,iteration_range=(0,0),device=None):
    """Exact pair+main effects; official bounded-batch backend is the default.

    ``backend='conditional'`` selects the independently validated conditional
    on/off implementation. Recursive Numba disk caching is deliberately off:
    Windows cold-process cache loading failed during validation. Each process
    compiles once; subsequent calls within that process reuse the compiled code.
    """
    if backend=='native':
        return native_exact_pair_shap(booster,X,feature_i,feature_j,ordinary=ordinary,
            n_jobs=n_jobs,batch_rows=batch_rows,iteration_range=iteration_range,device=device)
    if backend=='conditional':
        return conditional_exact_pair_shap(booster,X,feature_i,feature_j,ordinary=ordinary,
            n_jobs=n_jobs,ordinary_batch_rows=ordinary_batch_rows,iteration_range=iteration_range)
    raise ValueError('backend must be native or conditional')


def validate_device_against_cpu(booster,X,feature_i,feature_j,*,device='cuda',
                               batch_rows=1024,n_jobs=4,tolerance=1e-4):
    """Verify one real fitted model/sample without changing its weights/device."""
    reference=native_exact_pair_shap(booster,X,feature_i,feature_j,
        device='cpu',batch_rows=128,n_jobs=n_jobs)
    candidate=native_exact_pair_shap(booster,X,feature_i,feature_j,
        device=device,batch_rows=batch_rows,n_jobs=n_jobs)
    fields=['pair_2phi','main_i','main_j','offdiag_row_sum_i','offdiag_row_sum_j','ordinary_i','ordinary_j']
    errors={name:float(np.max(np.abs(reference[name]-candidate[name]))) if len(reference[name]) else 0.0
            for name in fields}
    return {'passed':all(error<=tolerance for error in errors.values()),
        'tolerance_absolute':tolerance,'errors':errors,'n_rows':len(reference['pair_2phi']),
        'CPU_metadata':reference['metadata'],'candidate_metadata':candidate['metadata']}


# MIT-licensed SHAP reference algorithm copyright and permission notice.
SHAP_REFERENCE_LICENSE = """
The MIT License (MIT)
Copyright (c) 2018 Scott Lundberg

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
