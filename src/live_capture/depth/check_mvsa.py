import numpy as np, cv2
from pathlib import Path
run=Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture")
files=sorted(Path("fusion/depth_mvsa").glob("*.npz"))
tot=np.zeros(8); conf=[0,0,0]; glass=[]
for f in files[::8]:
    d=np.load(f); tot+=np.bincount(d["source"].ravel(),minlength=8)[:8]; c=d["confidence"]; conf[0]+=(c>=0.99).mean(); conf[1]+=(c>=0.3).mean(); conf[2]+=1
    glass.append(((d["source"]==3).mean(),f))
s=tot/tot.sum()
print("share: mvs %.2f mono %.2f glass %.2f consensus %.2f holefill %.2f | views-agree %.2f usable %.2f"%(s[1],s[2],s[3],s[5],s[6],conf[0]/conf[2],conf[1]/conf[2]))
glass.sort(reverse=True)
pick=[glass[0][1],glass[len(glass)//20][1],files[len(files)//10],files[len(files)*3//5]]
rows=[]
for f in pick:
    d=np.load(f); img=cv2.resize(cv2.imread(str(run/"sfm/undistorted/images"/(f.stem+".jpg"))),(267,477))
    mvs=np.nan_to_num(np.load("fusion/mvsa/"+f.stem+".npz")["depth"].astype(np.float32))
    hi=np.percentile(d["depth"],97)
    col=lambda z: np.where(z[...,None]>0, cv2.applyColorMap((np.clip(z/hi,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO),0).astype(np.uint8)
    g=img.copy(); g[d["source"]==3]=(0.4*g[d["source"]==3]+0.6*np.array([255,0,255])).astype(np.uint8)
    rows.append(np.hstack([img,col(mvs),col(d["depth"]),g]))
cv2.imwrite("fusion/check_mvsa.jpg",np.vstack(rows))
