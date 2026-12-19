"""Calculate the full X–Gamma–R spectra directly from two separate learned H(R)."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

ROOT = Path(__file__).resolve().parents[2] / 'data/bands/FigS7'
DATA = ROOT/'data'
N = 2808
OCC = 2160
IDS = np.arange(25,94)
TICKS = np.array([0,25,68])


def reference():
    folder = DATA/'wannier90'
    labels = [s.split() for s in (folder/'MAPbI3_band.labelinfo.dat').read_text().splitlines() if s.strip()]
    assert [s[0] for s in labels]==['G','X','G','R']
    ticks = np.array([int(s[1])-1 for s in labels])
    assert np.array_equal(ticks,[0,25,50,93])
    nodes = np.array([s[3:6] for s in labels],float)
    np.testing.assert_array_equal(nodes,[[0,0,0],[.5,0,0],[0,0,0],[.5,.5,.5]])
    # Use exact fractions from the path endpoints as in the original figure.
    k = np.empty((94,3))
    for a,b,ka,kb in zip(ticks,ticks[1:],nodes,nodes[1:]):
        k[a:b+1] = np.linspace(ka,kb,b-a+1)
    rounded = np.loadtxt(folder/'MAPbI3_band.kpt',skiprows=1)[:,:3]
    np.testing.assert_allclose(k,rounded,atol=5.1e-7,rtol=0)
    raw = np.loadtxt(folder/'MAPbI3_band.dat.gz').reshape(N,94,2)
    assert np.all(raw[:,:,0]==raw[0,:,0]) and np.isfinite(raw).all()
    np.testing.assert_array_equal(raw[:,:26,1],raw[:,50:24:-1,1])
    dft = raw[:,IDS,1].T.copy()
    x = raw[0,IDS,0]-raw[0,25,0]
    assert (np.diff(x)>0).all() and len(np.unique(k[IDS], axis=0))==69
    assert (np.diff(dft,axis=1)>=-1e-7).all()
    return k[IDS], x, dft


def solve_one(t):
    phases = np.exp(2j*np.pi*(translations @ points[t]))
    mat = np.zeros((N,N),dtype=np.complex128,order='F')
    # Each (R,i,j) is unique, but several translations can share (i,j).
    for phase,(rows,cols,val) in zip(phases,parts):
        mat[rows,cols] += phase*val
    trace = mat.trace().real
    mat += mat.conj().T
    mat *= .5
    eig = eigvalsh(mat,overwrite_a=True,lower=True,check_finite=False,driver='evd')
    assert np.isfinite(eig).all() and (np.diff(eig)>=0).all()
    return t, eig, abs(eig.sum()-trace)


def diagonalize(hr, workers, indices):
    global points,translations,parts
    points,_,_ = reference()
    indices = np.asarray(indices, dtype=int)
    with np.load(hr) as a:
        assert int(a['num_wann'])==N and int(a.get('index_base',0))==0
        r,c,tr,v = (a[key] for key in ('row','col','translations','values'))
    assert len(v)==1263958 and np.isfinite(v).all() and np.max(abs(tr))==1
    code = (tr.astype(np.int32)+1) @ np.array([9,3,1])
    _, ix, ids = np.unique(code,return_index=True,return_inverse=True)
    translations = tr[ix].astype(float)
    assert len(ix)==27
    parts = []
    for j in range(len(ix)):
        select = ids==j
        rr,cc = r[select],c[select]
        assert np.unique(rr*N+cc).size==len(rr)
        parts.append((rr,cc,v[select]))
    eigs = np.empty((len(indices),N))
    positions = {t:i for i,t in enumerate(indices)}
    errors = []
    print('Diagonalizing', Path(hr).name, len(indices), 'wavevectors,', workers, 'workers', flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as pool:
        for idx,en,error in pool.map(solve_one,indices):
            eigs[positions[idx]] = en
            errors.append(float(error))
            if len(errors)%10==0:
                print(len(errors),'of',len(indices),flush=True)
    assert len(errors)==len(indices) and max(errors)<1.e-8
    return eigs
