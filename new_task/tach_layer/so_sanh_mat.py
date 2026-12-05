"""Ảnh đối chiếu mắt: mỗi bé 1 hàng = mặt dataset | mặt model (mở mắt) | model nhắm mắt | model liếc. Cùng tỉ lệ theo bề ngang mặt."""
import os,sys,json,numpy as np,cv2
HERE=os.path.dirname(os.path.abspath(__file__)); B3=os.path.join(HERE,"..","..","buoc3_ghep_model"); sys.path.insert(0,os.path.join(B3,"eye_lab"))
from PIL import Image, ImageDraw
import eyecore
KQ=os.path.join(HERE,"ket_qua_new"); lm=json.load(open(os.path.join(B3,"landmarks_pixar.json")))
ids=sys.argv[1:] or [f"{i:04d}" for i in range(1,21)]
box=(330,640,790,980); W,H=box[2]-box[0],box[3]-box[1]; rows=[]
for pid in ids:
    mdir=os.path.join(KQ,pid,"KET_QUA","model")
    if not os.path.isdir(mdir): continue
    st=eyecore.load_texs(mdir); moc=os.path.join(mdir,[f for f in os.listdir(mdir) if f.endswith(".moc3")][0])
    full=os.path.join(HERE,"..","20_be","output",f"{int(pid):02d}.png"); src=np.array(Image.open(full).convert("RGB")); S=src.shape[0]
    l=np.float32(lm[pid])*S/512; k=431/(l[454,0]-l[234,0]); ex=l[[33,133,362,263],0].mean(); ey=l[[33,133,362,263],1].mean()
    Md=np.float32([[k,0,(556-box[0])-k*ex],[0,k,(835-box[1])-k*ey]])
    t=[cv2.warpAffine(src,Md,(W,H),flags=cv2.INTER_AREA,borderValue=(255,255,255))]
    for P in ({},{"ParamEyeLOpen":0,"ParamEyeROpen":0},{"ParamEyeBallX":0.6,"ParamAngleX":15}):
        tmp=os.path.join(HERE,"_pose_tmp.json"); eyecore.dump(moc,tmp,P); Dp,_=eyecore.load_pose(tmp); t.append(eyecore.render(Dp,st,box))
    row=np.concatenate(t,1); im=Image.fromarray(row); ImageDraw.Draw(im).text((6,4),pid,fill=(255,0,0)); rows.append(np.array(im))
out=np.concatenate(rows,0); Image.fromarray(out).save(os.path.join(KQ,"so_sanh_mat.png")); print(out.shape)
