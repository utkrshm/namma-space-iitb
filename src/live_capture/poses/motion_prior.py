from probe import load,out,Rot,np,n,p,Q,t,a

r,c,R=load('sparse_gp3/0')
ids=np.array(sorted(r.points3D.keys()))
xyz=np.array([r.point3D(i).xyz for i in ids])
obs=[]
for i,img in enumerate(sorted(r.images.values(),key=lambda x:x.name)):
    pts=img.get_observation_points2D()
    if len(pts)==0: continue
    j=np.searchsorted(ids,[pt.point3D_id for pt in pts])
    uv=img.camera.cam_from_img(np.array([pt.xy for pt in pts]))
    obs.append(np.c_[j,np.full(len(j),i),uv])
obs=np.vstack(obs)
j,i=obs[:,:2].astype(int).T
z=np.sum((xyz[j]-c[i])*R[i,:,2],1)
valid=(z>.04)&(z<25)&np.isfinite(obs).all(1)
count=np.bincount(j[valid],minlength=len(ids))
hold=valid&(count[j]>=6)&((i*37+j*61)%17==0)
train=valid&~hold&(count[j]>=3)
sel=np.bincount(j[train],minlength=len(ids))>=3
train &= sel[j]; hold &= sel[j]
print('train/held/points',train.sum(),hold.sum(),sel.sum())
obs[:,0]=np.cumsum(sel)[j]-1
up=np.median((R@Q[:,1,:,None])[:,:,0],0);up/=np.linalg.norm(up)
good=a[:,8]==1
scale=np.linalg.norm(p[good]-p[good].mean(0))/np.linalg.norm(c[good]-c[good].mean(0))
print('initial scale',scale)
cams=np.c_[c*scale,Rot.from_matrix(R.transpose(0,2,1)).as_rotvec()]
steps=[]
for stride in [1,4,12]:
    i=np.arange(n-stride); k=i+stride
    dt=t[k]-t[i];d=c[k]-c[i];v=((R[i]@Q[i].transpose(0,2,1))@(p[k]-p[i])[:,:,None])[:,:,0]
    size=np.linalg.norm(v,axis=1)
    cosine=(d*v).sum(1)/np.maximum(1e-8,size*np.linalg.norm(d,axis=1))
    ok=(cosine>.75)&(size<1.6*dt)&(size>.005)
    gain=np.where(ok,5/(.02+.18*size),1/(.04+.4*dt))
    steps.append(np.c_[i,k,np.where(ok[:,None],v,0),gain])
    print('accepted',stride,ok.sum())
with (out/'input.bin').open('wb') as file:
    for arr in [cams,xyz[sel]*scale,obs[train],np.vstack(steps)]:
        np.array(arr.size,dtype=np.int64).tofile(file);arr.astype(float).tofile(file)
np.savez(out/'audit.npz',ids=ids[sel],held=obs[hold],up=up,scale=scale,xyz=xyz[sel]*scale,cams=cams)
