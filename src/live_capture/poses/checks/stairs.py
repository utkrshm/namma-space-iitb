"""Height of the two stair segments for a model (user: true climb about 1 m). stairs.py <model_dir>..."""
import json, sys, numpy as np, pycolmap
R='/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture'
ts={f['name']:f['timestamp_s'] for f in json.load(open(R+'/frames/frames.json'))['frames']}
F=np.array(json.load(open('/home/utkarsh/final_capture/raw/PT_20261216_103001/track.json'))['frames'],float)
for d in sys.argv[1:]:
    rec=pycolmap.Reconstruction(d); L=sorted((ts[i.name],tuple(i.projection_center())) for i in rec.images.values())
    t=np.array([a for a,_ in L]); C=np.array([b for _,b in L])
    k=(t<115.7)&(F[np.minimum(np.searchsorted(F[:,0],t),len(F)-1),8]==1)
    X=C[k]; Y=np.stack([np.interp(t[k],F[:,0],F[:,c]) for c in (1,2,3)],1); Xc,Yc=X-X.mean(0),Y-Y.mean(0)
    U,S,Vt=np.linalg.svd(Yc.T@Xc/len(X)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); Rm=U@D@Vt; s=(S*np.diag(D)).sum()/Xc.var(0).sum()
    h=s*(C-X.mean(0))@(Rm.T@np.array([0,1.0,0])); m=t/60
    med=lambda a,b: float(np.median(h[(m>=a)&(m<b)]))
    step=np.linalg.norm(np.diff(C,axis=0),axis=1)
    print(d.split('sfm_gpu/')[-1], f"climb1 {med(18.0,18.3)-med(17.0,17.6):.2f} m, climb2 {med(20.45,20.95)-med(19.3,19.9):.2f} m, jumps {int((step>12*np.median(step)).sum())}, ARCore rmse {np.sqrt((np.linalg.norm(s*Xc@Rm.T-Yc,axis=1)**2).mean()):.2f}")
