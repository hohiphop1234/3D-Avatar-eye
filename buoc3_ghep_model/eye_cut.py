"""EYE_STYLE = dataset_cut: cắt lớp mắt thật từ ảnh dataset (lòng trắng, tròng, viền mi) rồi đặt vào rig.

- cut_layers: tách 3 lớp từ ảnh dataset (ưu tiên bản 1024 trong new_task/20_be/output) bằng mask của _b3_parts:
    lòng trắng = khe mắt thật (tròng được inpaint bằng lòng trắng), tròng = pixel thật, hoàn thiện thành hình tròn rồi cắt phẳng
    ngay dưới viền mi (rig không có clipping mask nên tròng phải tự cắt), viền mi = phần tối so với da (tách alpha khỏi màu da).
- place_eye: một phép co giãn chung cho 3 lớp (giữ nguyên vị trí tương đối như dataset); cỡ theo tỉ lệ mắt/mặt của bé,
    vị trí chọn sao cho viền mi nằm trong lưới Eyelid_L, khe mắt trong Sclera_L, tròng trong Pupil_L.
- apply: nướng vào Sclera_L / Pupil_L / Eyelid_L; MN_L (mi lúc nhắm) lấy lại nét rig gốc, đổi màu theo viền mi;
    DA_L (mí da khi nhắm) đổi về tông da mặt quanh mắt cho khỏi lộ vòm sáng.
"""

import os,json,numpy as np,cv2
from PIL import Image
NT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","new_task"))
def _L(p): return np.array(Image.open(p).convert("RGBA"))
def _up(m,S): return cv2.resize(m.astype(np.float32),(S,S),interpolation=cv2.INTER_LINEAR)

def cut_layers(pid, parts_dir, full_path, side="L"):
    src=_L(full_path)[...,:3].astype(np.float32); S=src.shape[0]; g=S/1024.0
    K=lambda k: max(3,int(round(k*g))|1)
    def part(n):
        p=os.path.join(parts_dir,pid,n+".png"); return _L(p)[...,3].astype(np.float32) if os.path.exists(p) else None
    half=lambda m: (m.__setitem__((slice(None),slice(m.shape[1]//2,None)),0) or m) if side=="L" else (m.__setitem__((slice(None),slice(0,m.shape[1]//2)),0) or m)
    eyes=half(part("eyes")); iris=part("iris_left" if side=="L" else "iris_right"); lash=part("lashes_left" if side=="L" else "lashes_right")
    face=part("face")
    E=_up(eyes,S)>100; I=_up(iris,S)>128; La=(_up(lash,S)>100) if lash is not None else np.zeros_like(E)
    ys,xs=np.nonzero(E|La); m=int(24*g)+2
    x0,y0,x1,y1=max(xs.min()-m,0),max(ys.min()-m,0),min(xs.max()+m,S),min(ys.max()+m,S)
    C=src[y0:y1,x0:x1]; E,I,La=E[y0:y1,x0:x1],I[y0:y1,x0:x1],La[y0:y1,x0:x1]
    h,w=E.shape; ell=lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    near=cv2.dilate((E|La).astype(np.uint8),ell(K(17)))>0
    lab=cv2.cvtColor(C.astype(np.uint8),cv2.COLOR_RGB2LAB).astype(np.float32); Lum=lab[...,0]; chroma=np.hypot(lab[...,1]-128,lab[...,2]-128)
    skin_px=~(cv2.dilate((E|La).astype(np.uint8),ell(K(9)))>0)
    skin=np.median(C[skin_px],0); skinL=np.median(Lum[skin_px])
    # tròng: fit đường tròn trên biên (bỏ đoạn biên trên chạm mí)
    cnts,_=cv2.findContours(I.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    pts=max(cnts,key=cv2.contourArea)[:,0,:].astype(np.float32)
    iy0,iy1=pts[:,1].min(),pts[:,1].max()
    keep=pts[:,1]>iy0+0.25*(iy1-iy0)
    P=pts[keep]; Am=np.c_[2*P,np.ones(len(P))]; bm=(P**2).sum(1); cx,cy,cc=np.linalg.lstsq(Am,bm,rcond=None)[0]; r=float(np.sqrt(cc+cx*cx+cy*cy))
    # lòng trắng / khe mắt
    white=(Lum>skinL+8)&(chroma<22)&near
    O=(white|I).astype(np.uint8)
    O=cv2.morphologyEx(O,cv2.MORPH_CLOSE,ell(K(9)))
    n,labm,st,_=cv2.connectedComponentsWithStats(O); 
    if n>2: O=(labm==1+np.argmax(st[1:,cv2.CC_STAT_AREA])).astype(np.uint8)
    ff=O.copy(); cv2.floodFill(ff,np.zeros((h+2,w+2),np.uint8),(0,0),1); O=(O|(ff==0)).astype(bool)
    O=cv2.morphologyEx(O.astype(np.uint8),cv2.MORPH_OPEN,ell(K(5)))>0
    # mép trên khe mắt theo cột
    cols=np.nonzero(O.any(0))[0]; top=np.full(w,np.nan); bot=np.full(w,np.nan)
    for x in cols: yy=np.nonzero(O[:,x])[0]; top[x]=yy.min(); bot[x]=yy.max()
    # viền mi = phần tối so với da, quanh mép trên / đuôi mắt, ngoài khe mắt
    dark=np.percentile(C[near&~O&(Lum<skinL-30)].reshape(-1,3),5,axis=0) if (near&~O&(Lum<skinL-30)).sum()>20 else np.float32([40,25,20])
    a=np.max((skin[None,None]-C)/np.maximum(skin-dark,8)[None,None],2); a=np.clip((a-0.12)/0.88,0,1)
    yy=np.arange(h)[:,None]; xx=np.arange(w)[None,:]
    ctr=np.nanmean(top+bot)/2 if len(cols) else h/2
    topf=np.interp(np.arange(w),cols,top[cols]); botf=np.interp(np.arange(w),cols,bot[cols])
    upper=yy<(topf[None,:]+0.35*(botf-topf)[None,:])
    reg=cv2.dilate((La|(near&upper)).astype(np.uint8),ell(5))>0
    reg&=~(cv2.erode(O.astype(np.uint8),ell(3))>0)
    lashA=a*reg
    # bỏ chấm lẻ
    nb,lb,sb,_=cv2.connectedComponentsWithStats((lashA>0.3).astype(np.uint8))
    if nb>2:
        big=sb[1:,cv2.CC_STAT_AREA].max(); okc=[j for j in range(1,nb) if sb[j,cv2.CC_STAT_AREA]>=0.08*big]
        keepm=cv2.dilate(np.isin(lb,okc).astype(np.uint8),ell(5))>0; lashA=lashA*keepm
    lashRGB=np.clip((C-(1-lashA[...,None])*skin)/np.maximum(lashA[...,None],1e-3),0,255)
    lashRGB=np.where(lashA[...,None]>0.05,lashRGB,dark)
    # lòng trắng: bỏ tròng bằng inpaint từ lòng trắng
    hole=(cv2.dilate(I.astype(np.uint8),ell(5))>0)
    rgb8=C.astype(np.uint8); known=O&~hole
    sclRGB=cv2.inpaint(rgb8,(~known).astype(np.uint8),9,cv2.INPAINT_TELEA).astype(np.float32)
    sclA=cv2.GaussianBlur(O.astype(np.float32),(0,0),0.8)
    # tròng: hoàn thiện hình tròn, cắt phẳng dưới viền mi (dư lên 'margin' px để khi đảo mắt không hở)
    circ=np.hypot(xx-cx,yy-cy)<=r
    irRGB=cv2.inpaint(rgb8,(~(I&circ)).astype(np.uint8),7,cv2.INPAINT_TELEA).astype(np.float32)
    margin=max(3,int(0.10*r))
    cut=yy>=(topf[None,:]-margin)
    irA=np.clip(r-np.hypot(xx-cx,yy-cy)+0.5,0,1)*cut
    irA=cv2.GaussianBlur(irA.astype(np.float32),(0,0),0.6)
    info=dict(box=(x0,y0,x1,y1),skin=skin,circle=(cx,cy,r),open_w=float(cols.max()-cols.min()+1),open_h=float(np.nanmax(botf-topf)),
              lash_bottom=topf,dark=dark,cols=(cols.min(),cols.max()))
    pm=lambda rgb,al: np.dstack([rgb*al[...,None],al*255]).astype(np.float32)
    return dict(sclera=pm(sclRGB,sclA),iris=pm(irRGB,irA),lash=pm(lashRGB,lashA),open=O,info=info)

def face_width(pid,parts_dir,S,yc):
    f=_L(os.path.join(parts_dir,pid,"face.png"))[...,3]; f=_up(f,S)>128
    xs=np.nonzero(f[int(yc)])[0]; return float(xs.max()-xs.min()), float((xs.max()+xs.min())/2)


EYE_GAIN=float(os.environ.get("EYE_GAIN","1.0"))
def mesh_mask(D,n,size):
    m=np.zeros((size[1],size[0]),np.uint8)
    for t in D[n]["idx"]: cv2.fillConvexPoly(m,np.round(D[n]["xy"][t]*16).astype(np.int32),1,cv2.LINE_8,4)
    return m>0
def place_eye(L,D,size,pid,parts_dir,S):
    inf=L["info"]; bx0,by0,_,_=inf["box"]
    c0,c1=inf["cols"]; ecx=(c0+c1)/2
    ctr_y=float(np.nanmean(inf["lash_bottom"][c0:c1+1]))+inf["open_h"]/2
    lmp=os.path.join(os.path.dirname(os.path.abspath(__file__)),"landmarks_pixar.json")
    lm=(json.load(open(lmp,encoding="utf-8")).get(pid) if os.path.exists(lmp) else None)
    if lm:
        lm=np.float32(lm)*S/512.0; fw=float(lm[454,0]-lm[234,0]); fcx=float((lm[454,0]+lm[234,0])/2)
    else:
        fw,fcx=face_width(pid,parts_dir,S,by0+ctr_y)
    face=mesh_mask(D,"face",size); ys=np.nonzero(face.any(1))[0]
    sc=mesh_mask(D,"Sclera_L",size); scy=np.nonzero(sc.any(1))[0]; ry=int((scy.min()+scy.max())/2)
    xs=np.nonzero(face[ry])[0]; rfw=xs.max()-xs.min(); rfcx=(xs.max()+xs.min())/2
    s0=EYE_GAIN*rfw/fw
    masks={k:mesh_mask(D,n,size) for k,n in (("sclera","Sclera_L"),("iris","Pupil_L"),("lash","Eyelid_L"))}
    scx=np.nonzero(sc.any(0))[0]; scx=(scx.min()+scx.max())/2
    best=None
    for f in np.arange(1.0,0.79,-0.03):
        s=s0*f
        x_t=rfcx+s*((bx0+ecx)-fcx); x_t=float(np.clip(x_t,scx-12,scx+12))
        lb=inf["lash_bottom"]; lb_c=float(np.nanmean(lb[int(ecx)-3:int(ecx)+4]))
        for ty_t in np.arange(812,780,-1.0):   # vị trí mép trên khe mắt (giữa) trên canvas
            tx=x_t-s*ecx; ty=ty_t-s*lb_c
            M=np.float32([[s,0,tx],[0,s,ty]]); cov={}
            for k in ("sclera","iris","lash"):
                a=cv2.warpAffine(L[k][...,3],M,size,flags=cv2.INTER_LINEAR)
                tot=(a>128).sum(); cov[k]=((a>128)&masks[k]).sum()/max(tot,1)
            ok=cov["sclera"]>=0.99 and cov["iris"]>=0.975 and cov["lash"]>=0.93
            score=min(cov["sclera"]/0.99,cov["iris"]/0.975,cov["lash"]/0.93)
            cand=(ok,score,f,ty_t,M,cov)
            if best is None or (cand[0],min(cand[1],1.0)+0.01*cand[2])>(best[0],min(best[1],1.0)+0.01*best[2]): best=cand
        if best[0]: break
    ok,score,f,ty_t,M,cov=best
    return M,dict(ok=bool(ok),scale=float(M[0,0]),s0=float(s0),f=float(f),top_y=float(ty_t),cov={k:round(float(v),4) for k,v in cov.items()})


FACE_PAGE = None  # (chỉ số trang, trang texture mặt gốc đã lấp hốc mắt, premultiplied) cho bộ phận hoc_mat


def full_image(pid):
    """Ảnh dataset độ phân giải cao nhất có được."""
    for d in [os.environ.get("EYE_FULL_DIR"), os.path.join(NT, "20_be", "output")]:
        if d:
            for name in (f"{int(pid):02d}.png", f"{pid}.png"):
                p = os.path.join(d, name)
                if os.path.exists(p):
                    return p
    return None


def apply(sh, D, texs, pid, size):
    global FACE_PAGE
    FACE_PAGE = None
    """Nướng mắt cắt từ dataset vào texs (premultiplied 0-255, sửa tại chỗ). Trả info (độ phủ, cỡ) hoặc None."""
    full = full_image(pid) or os.path.join(sh.PIXAR_FULL, f"{pid}.png")
    if not os.path.exists(full) or not os.path.exists(os.path.join(sh.PARTS, pid, "iris_left.png")):
        return None
    L = cut_layers(pid, sh.PARTS, full)
    S = np.array(Image.open(full)).shape[0]
    M, info = place_eye(L, D, size, pid, sh.PARTS, S)
    _, base = sh.load_textures()
    for n in ("Sclera_L", "Pupil_L", "Eyelid_L"):
        ti = D[n]["tex"]; texs[ti][sh.uv_mask(D, [n], texs[ti].shape[0])] = 0
    for k, n in (("sclera", "Sclera_L"), ("iris", "Pupil_L"), ("lash", "Eyelid_L")):
        cv = cv2.warpAffine(L[k], M, size, flags=cv2.INTER_LINEAR, borderValue=0)
        mm = cv2.GaussianBlur(cv2.erode(mesh_mask(D, n, size).astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), 1.0)
        sh.bake(cv * mm[..., None], D, texs, [n])
    # MN_L: nét mi nhắm của rig gốc, màu viền mi dataset
    ti = D["MN_L"]["tex"]; bt = base[ti] if base[ti].shape == texs[ti].shape else cv2.resize(base[ti], texs[ti].shape[:2][::-1])
    mn = sh.uv_mask(D, ["MN_L"], texs[ti].shape[0]); texs[ti][mn] = bt[mn]
    a = texs[ti][..., 3:][mn]; texs[ti][..., :3][mn] = np.float32(L["info"]["dark"]) * a / 255
    # Da hốc mắt: texture mặt của rig có mảng bóng cam đậm vẽ cho mắt to cũ (lộ thành quầng dưới mắt nhỏ và thành vòm khi nhắm).
    # Lấp vùng đó bằng da trơn nội suy từ da xung quanh, trên trang texture GỐC của rig (out_giu_mat giữ da mặt gốc) -> FACE_PAGE
    cp = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"mesh_{sh.RIG_NAME}_closed.json")
    Dc = {}
    if os.path.exists(cp):
        mc = json.load(open(cp, encoding="utf-8")); c = mc["canvas"]
        for dc in mc["drawables"]:
            p = np.array(dc["pos"], np.float32).reshape(-1, 2)
            if dc["id"] in D:
                Dc[dc["id"]] = dict(D[dc["id"]]); Dc[dc["id"]]["xy"] = np.stack([p[:, 0] * c["PixelsPerUnit"] + c["CanvasOriginX"], c["CanvasOriginY"] - p[:, 1] * c["PixelsPerUnit"]], 1)
    reg = np.zeros((size[1], size[0]), bool)
    for n in ("Sclera_L", "Sclera_R", "DA_L", "DA_R"):
        if n in D: reg |= mesh_mask(D, n, size)
        if n in Dc: reg |= mesh_mask(Dc, n, size)
    reg = cv2.dilate(reg.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    fpage = [t.copy() for t in base]
    fr, _ = sh.render(D, fpage, [sh.FACE], size)
    known = ((fr[..., 3] > 250) & ~reg).astype(np.float32)
    rgb = fr[..., :3] / np.maximum(fr[..., 3:], 1e-6)
    # khuếch tán (giải Laplace): da bên trong vùng lấp chuyển mượt từ mép, không có bậc/vòng
    ys, xs = np.nonzero(reg); y0, y1, x0, x1 = max(ys.min() - 20, 0), ys.max() + 21, max(xs.min() - 20, 0), xs.max() + 21
    kn = known[y0:y1, x0:x1] > 0; cur = rgb[y0:y1, x0:x1].copy()
    den = cv2.GaussianBlur(kn.astype(np.float32), (0, 0), 15); num = cv2.GaussianBlur(cur * kn[..., None], (0, 0), 15)
    cur[~kn] = (num / np.maximum(den[..., None], 1e-6))[~kn]
    small = cv2.resize(cur, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA); ksm = cv2.resize(kn.astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    ref_s = small.copy()
    for _ in range(400):
        small = cv2.blur(small, (3, 3)); small[ksm] = ref_s[ksm]
    big = cv2.resize(small, cur.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    for _ in range(150):
        big = cv2.blur(big, (3, 3)); big[kn] = cur[kn]
    fill = rgb.copy(); fill[y0:y1, x0:x1] = big
    wgt = cv2.GaussianBlur(reg.astype(np.float32), (0, 0), 4)[..., None]
    clean = fr.copy(); clean[..., :3] = (rgb * (1 - wgt) + fill * wgt) * fr[..., 3:]
    sh.bake(clean, D, fpage, [sh.FACE], only=(wgt[..., 0] > 0.01).astype(np.uint8))
    FACE_PAGE = (D[sh.FACE]["tex"], fpage[D[sh.FACE]["tex"]])
    # DA_L (mí da phủ xuống khi nhắm): đúng da mặt (đã lấp) nằm dưới DA ở tư thế nhắm -> nhắm mắt không lộ vòm da khác màu
    if "DA_L" in Dc:
        fr2, _ = sh.render(D, fpage, [sh.FACE], size)
        ti = D["DA_L"]["tex"]; dm = sh.uv_mask(D, ["DA_L"], texs[ti].shape[0])
        a0 = texs[ti][..., 3].copy()
        tmp = list(texs); tmp[ti] = texs[ti].copy(); sh.bake(fr2, {"DA_L": Dc["DA_L"]}, tmp, ["DA_L"])
        val = (dm & (tmp[ti][..., 3] > 200)).astype(np.float32)
        rgbd = tmp[ti][..., :3] / np.maximum(tmp[ti][..., 3:], 1e-6)
        num = cv2.GaussianBlur(rgbd * val[..., None], (0, 0), 3); den = cv2.GaussianBlur(val, (0, 0), 3)[..., None]
        rgbd = np.where(val[..., None] > 0, rgbd, num / np.maximum(den, 1e-6))   # texel mép DA cũng lấy màu da, khỏi lộ viền
        others = sh.uv_mask(D, [n for n in D if D[n]["tex"] == ti and n not in ("DA_L", "DA_R")], texs[ti].shape[0])
        pad = (cv2.dilate(dm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~others   # đệm quanh đảo UV: lấy mẫu song tuyến ở mép đọc vào đây
        hv = (den[..., 0] > 1e-3).astype(np.float32)
        num = cv2.GaussianBlur(rgbd * hv[..., None], (0, 0), 4); den2 = cv2.GaussianBlur(hv, (0, 0), 4)[..., None]
        rgbd = np.where(hv[..., None] > 0, rgbd, num / np.maximum(den2, 1e-6)); den = np.maximum(den, den2)
        ok = (dm | pad) & (den[..., 0] > 1e-3)
        texs[ti][..., :3][ok] = (rgbd * a0[..., None])[ok]
    info["full"] = os.path.basename(full)
    print(f"  mắt dataset_cut: cỡ {info['scale']:.2f} (mục tiêu {info['s0']:.2f}), phủ {info['cov']}{'' if info['ok'] else ' ⚠ CẦN XEM'}", flush=True)
    return info
