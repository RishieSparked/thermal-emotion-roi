"""
Trains the deepest layers of the emotion network on this dataset, and averages the result
with models/emotion_net.py. Needs onnx2torch (pip install onnx2torch). About 10 minutes.

    python experiments/fine_tune.py --weights enet_b0_8_best_vgaf.onnx \
        --visible my_dataset/visual --thermal my_dataset/thermal_sorted --grouping 7

12 epochs, learning rate 3e-4 for the network and 1e-3 for the new last layer, two runs
averaged. These were fixed beforehand. No test data is used to stop or to choose.
"""
import argparse
import sys,warnings,json,time; warnings.filterwarnings('ignore'); sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent.parent))
import numpy as np,cv2,onnx,torch,torch.nn as nn,torch.nn.functional as FN,onnxruntime as ort,torchvision
from onnx.utils import Extractor; from onnx2torch import convert
from core.pairs import load_pairs; from core.preprocess import FacePreprocessor; from models.emotion_net import describe, EmotionNet, fit, folds_by_clip, from_average, per_clip
parser=argparse.ArgumentParser(); [parser.add_argument(f'--{x}',required=True) for x in('weights','visible','thermal')]
parser.add_argument('--grouping',type=int,default=0,help='which way to group the people'); parser.add_argument('--epochs',type=int,default=12); args=parser.parse_args()
ALL,E=load_pairs(args.visible,args.thermal); found={}
for p in ALL: found.setdefault(p.clip,[]).append(p)
P=[v[i] for v in found.values() for i in np.unique(np.linspace(0,len(v)-1,8).round().astype(int))]     # eight moments of each clip
y=np.array([p.label for p in P]); who=np.array([p.person for p in P]); clip=np.array([p.clip for p in P]); n=len(y); K=len(E)
m=onnx.shape_inference.infer_shapes(onnx.load(args.weights)); ex=Extractor(m); inp=m.graph.input[0].name; CUT='input.307'
front=ort.InferenceSession(ex.extract_model([inp],[CUT]).SerializeToString(),providers=['CPUExecutionProvider'])
tail_onnx=ex.extract_model([CUT],['onnx::Flatten_951'])
chk=ort.InferenceSession(m.SerializeToString(),providers=['CPUExecutionProvider'])
def tail(): return convert(tail_onnx)
mu,sd=np.array([.485,.456,.406]),np.array([.229,.224,.225]); prep=FacePreprocessor()
def crop(f):
    i=cv2.imread(str(f)); d=prep.detector.detect(i); c=prep.detector.crop_face(i,d[0]['box']) if d else i; return cv2.resize(c if c.size else i,(224,224))
vis=[crop(p.visible) for p in P]; th=[cv2.resize(prep.face_from_file(p.thermal),(224,224)) for p in P]
def aug(i,r):
    M=cv2.getRotationMatrix2D((112,112),r.uniform(-10,10),r.uniform(.95,1.12)); M[:,2]+=r.uniform(-8,8,2); i=cv2.warpAffine(i,M,(224,224),borderMode=cv2.BORDER_REPLICATE)
    if r.random()<.5: i=i[:,::-1]
    return np.clip(i*r.uniform(.75,1.25)+r.uniform(-20,20),0,255)
def F(imgs): 
    x=np.stack([((i[:,:,::-1]/255.-mu)/sd).transpose(2,0,1) for i in imgs]).astype('f'); return np.concatenate([front.run(None,{inp:x[j:j+16]})[0] for j in range(0,len(x),16)])
A=0; r=np.random.default_rng(0); t0=time.time(); feats={}
for k,I in(('v',vis),('t',th)): feats[k]=[torch.from_numpy(F(I))]+[torch.from_numpy(F([aug(i.astype('f'),r) for i in I])) for _ in range(A)]
tt=tail().eval(); x=feats['v'][0][:4]
with torch.no_grad(): e=tt(x).flatten(1).numpy()
full=ex.extract_model([inp],['onnx::Flatten_951']); ref=ort.InferenceSession(full.SerializeToString()).run(None,{inp:np.stack([((i[:,:,::-1]/255.-mu)/sd).transpose(2,0,1) for i in vis[:4]]).astype('f')})[0].reshape(4,-1)
print('converted net matches original, max diff',abs(e-ref).max(),'cache s',round(time.time()-t0),'trainable',sum(p.numel() for p in tt.parameters()),flush=True)
W=torch.tensor(who_id:=np.unique(who,return_inverse=True)[1])
def centre(h,w): 
    o=[]; u,ix=torch.unique(w,return_inverse=True); s=torch.zeros(len(u),h.shape[1]).index_add_(0,ix,h); c=torch.bincount(ix).float()[:,None]; return h-(s/c)[ix]
def finetune(k,a,b,rel,seed):
    torch.manual_seed(seed); rg=np.random.default_rng(seed); net=tail().eval(); head=nn.Linear(1280,K); X=feats[k]; Y=torch.tensor(y); cw=torch.bincount(Y[a],minlength=K).float(); cw=cw.sum()/(K*cw)
    with torch.no_grad(): h=net(X[0][a]).flatten(1); h=centre(h,W[a]) if rel else h; mean,std=h.mean(0),h.std(0)+1e-3
    f=lambda x,w:(lambda h:head(FN.dropout(((centre(h,w) if rel else h)-mean)/std,.3,head.training)))(net(x).flatten(1))
    ps=[q for q in net.parameters() if q.requires_grad]; opt=torch.optim.AdamW([{'params':ps,'lr':3e-4},{'params':head.parameters(),'lr':1e-3}],weight_decay=.05); pe=np.unique(who[a]); steps=args.epochs*int(np.ceil(len(pe)/5)); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    for ep in range(args.epochs):
        for g in np.array_split(rg.permutation(pe),int(np.ceil(len(pe)/5))):
            i=torch.tensor(np.concatenate([rg.choice(np.where(clip==c)[0],2) for c in np.unique(clip[np.isin(who,g)])])); j=rg.integers(0,A+1,len(i)); x=torch.stack([X[q][s] for q,s in zip(j,i)])
            opt.zero_grad(); FN.cross_entropy(f(x,W[i]),Y[i],weight=cw,label_smoothing=.1).backward(); nn.utils.clip_grad_norm_(ps,1.); opt.step(); sch.step()
    head.eval()
    with torch.no_grad(): return torch.softmax(f(X[0][b],W[b]),1).numpy()
Y,W2,C2=(np.array([getattr(p,q) for p in ALL]) for q in('label','person','clip')); plain=[from_average(X,W2,C2) for X in describe(ALL,EmotionNet(args.weights)).values()]
fr,de=np.zeros((len(ALL),K)),np.zeros((n,K))
for a,b in folds_by_clip(Y,W2,C2,5,args.grouping):
    fr[b]=sum(fit(X[a],Y[a],C2[a]).predict_proba(X[b]) for X in plain)/2; ia,ib=(np.where(np.isin(who,W2[q]))[0] for q in(a,b))
    de[ib]=sum(finetune(k,ia,ib,1,s) for k in'vt' for s in(0,1))/4; print(f'round done after {time.time()-t0:.0f} s',flush=True)
fr,cy,cw=per_clip(fr,Y,W2,C2); de,_,_=per_clip(de,y,who,clip)
for name,v in(('emotion_net.py',fr),('fine-tuned',de),('average of both',(fr+de)/2)): print(f'{name:18} {(v.argmax(1)==cy).mean():.1%} of clips')
