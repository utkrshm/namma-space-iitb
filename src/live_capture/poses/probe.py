import json,sys
from pathlib import Path
import numpy as np, pycolmap as pc
from scipy.spatial.transform import Rotation as Rot
out=Path(__file__).resolve().parent
root=out.parent
fr=json.loads((root/'frames/frames.json').read_text())['frames']
raw=json.loads(Path('/home/utkarsh/final_capture/raw/PT_20261216_103001/track.json').read_text())
f=np.array(raw['frames'])
t=np.array([i['timestamp_s'] for i in fr]); n=len(t)
idx=np.array([i['index'] for i in fr]); a=f[idx]; p=a[:,1:4]
Q=Rot.from_quat(a[:,4:8]).as_matrix()@np.diag([1,-1,-1])
def load(name):
    r=pc.Reconstruction(root/'sfm_gpu'/name)
    imgs=sorted(r.images.values(),key=lambda i:i.name)
    assert [i.name for i in imgs]==[i['name'] for i in fr]
    return r,np.array([i.projection_center() for i in imgs]),np.array([i.cam_from_world().rotation.matrix().T for i in imgs])
if __name__=='__main__':
    r,c,R=load(sys.argv[1]);print(r.summary(),np.percentile(a[:,0]-t,[0,50,100]))
    g=R@Q[:,1,:,None];g=g[:,:,0];u=np.median(g[a[:,8]==1],0);u/=np.linalg.norm(u)
    v=(R[:-1].transpose(0,2,1)@np.diff(c,axis=0)[:,:,None])[:,:,0]; w=(Q[:-1].transpose(0,2,1)@np.diff(p,axis=0)[:,:,None])[:,:,0]
    print('minute, gravity angle p50/90, local direction cosine, AR/SfM travel, AR height, SfM raw height, local scale')
    for j in range(27):
        k=(t[:-1]//60==j);x=v[k];y=w[k]; l=np.linalg.norm(x,axis=1);h=np.linalg.norm(y,axis=1)
        print(j,np.round([*np.percentile(np.rad2deg(np.arccos(np.clip(g[:-1][k]@u,-1,1))),[50,90]),np.nanmedian((x*y).sum(1)/(l*h)),h.sum(),l.sum(),np.median(p[:-1][k,1]),np.median(c[:-1][k]@u),np.median(h/l)],3))
