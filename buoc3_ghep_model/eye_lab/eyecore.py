import json,os,numpy as np,cv2
from PIL import Image
HERE=os.path.dirname(os.path.abspath(__file__)); B3=os.path.dirname(HERE)
CORE=os.path.join(B3,"..","buoc4_xem_model","web_viewer","libs","live2dcubismcore.min.js")
def dump(moc,out,params):
    import subprocess
    subprocess.run(["node",os.path.join(HERE,"dump_pose.js"),CORE,moc,out,json.dumps(params)],check=True,capture_output=True)
def load_pose(path):
    m=json.load(open(path)); c=m["canvas"]; D={}
    for d in m["drawables"]:
        p=np.array(d["pos"],np.float32).reshape(-1,2)
        D[d["id"]]=dict(tex=d["tex"],order=d["order"],op=d["op"],idx=np.array(d["idx"]).reshape(-1,3),uv=np.array(d["uv"],np.float32).reshape(-1,2),
            xy=np.stack([p[:,0]*c["PixelsPerUnit"]+c["CanvasOriginX"],c["CanvasOriginY"]-p[:,1]*c["PixelsPerUnit"]],1))
    return D,(int(c["CanvasWidth"]),int(c["CanvasHeight"]))
def load_texs(model_dir):
    mj=[f for f in os.listdir(model_dir) if f.endswith(".model3.json")][0]
    files=json.load(open(os.path.join(model_dir,mj)))["FileReferences"]["Textures"]
    return [np.array(Image.open(os.path.join(model_dir,f)).convert("RGBA"),np.float32)/255 for f in files]
_PM={}
def _pm(texs,i):
    k=(id(texs[i]),i)
    if k not in _PM:
        t=texs[i].copy(); t[...,:3]*=t[...,3:]; _PM.clear() if len(_PM)>8 else None; _PM[k]=t
    return _PM[k]
def render(D,texs,box,names=None,bg=1.0,scale=1):
    """straight-alpha texs in [0,1]; renders drawables (sorted by order, op applied) in box (x0,y0,x1,y1) at scale."""
    x0,y0,x1,y1=box; W,H=(x1-x0)*scale,(y1-y0)*scale
    img=np.ones((H,W,3),np.float32)*bg
    for n in sorted(names or D, key=lambda n:D[n]["order"]):
        d=D[n]
        if d["op"]<=0: continue
        t=_pm(texs,d["tex"]); S=t.shape[0]; src=np.stack([d["uv"][:,0]*S,(1-d["uv"][:,1])*S],1)
        dst=(d["xy"]-[x0,y0])*scale
        if dst[:,0].max()<0 or dst[:,1].max()<0 or dst[:,0].min()>W or dst[:,1].min()>H: continue
        lay=np.zeros((H,W,4),np.float32)
        for tri in d["idx"]:
            q=dst[tri]; a0=np.maximum(np.floor(q.min(0)).astype(int)-1,0); a1=np.minimum(np.ceil(q.max(0)).astype(int)+2,(W,H))
            if a1[0]<=a0[0] or a1[1]<=a0[1]: continue
            A=cv2.getAffineTransform(src[tri].astype(np.float32),(q-a0).astype(np.float32))
            patch=cv2.warpAffine(t,A,(a1[0]-a0[0],a1[1]-a0[1]),flags=cv2.INTER_LINEAR,borderValue=0)
            m=np.zeros(patch.shape[:2],np.uint8); pts=np.round((q-a0)*16).astype(np.int32)
            cv2.fillConvexPoly(m,pts,1,cv2.LINE_8,4); m=m.astype(bool)
            lay[a0[1]:a1[1],a0[0]:a1[0]][m]=patch[m]
        a=lay[...,3:]*d["op"]; img=img*(1-a)+lay[...,:3]*d["op"]   # premultiplied (như PIXI/Cubism)
    return (np.clip(img,0,1)*255).astype(np.uint8)
