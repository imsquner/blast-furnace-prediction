"""Fresh NumPy training informed by the author's Apache-2.0 source.

Algorithm reference: dholzmueller/pytabkit default branch, archived under
author_source with blob hashes and license. This modified NumPy implementation
is NOT byte-exact PyTorch/pytabkit 1.7.3 reproduction: RNG, vectorization,
floating point, and member split generation differ. No pretrained weights.
"""
import numpy as np
from scipy.special import expit


def coslog4(t):return .5*(1-np.cos(2*np.pi*np.log2(1+15*t)))


class SourceNeural:
    def __init__(self,seed=11700,width=256,epochs=256,lr=.2,wd=.02,wd_factor_power=2):
        self.seed=seed;self.width=width;self.epochs=epochs;self.lr=lr;self.wd=wd
        self.wd_factor_power=wd_factor_power

    def initialize(self,x,dtype=np.float32):
        rng=np.random.default_rng(self.seed);dim=x.shape[1];self.dim=dim
        p={'frequency':rng.normal(0,.1,(dim,16)),'phase':rng.uniform(-np.pi,np.pi,(dim,16)),
           'projection':rng.uniform(-.25,.25,(dim,16,3)),'offset':rng.uniform(-.25,.25,(dim,3)),
           'scale':np.ones(4*dim)}
        p={k:v.astype(dtype) for k,v in p.items()}
        phase=2*np.pi*x[:,:,None]*p['frequency']+p['phase']
        emb=np.einsum('bdh,dhk->bdk',np.cos(phase),p['projection'])+p['offset']
        h=np.concatenate([emb.reshape(len(x),-1),x],axis=1)
        self.factors=[]
        for i,b in enumerate([self.width,self.width,self.width,1]):
            factor=1/np.sqrt(h.shape[1]);self.factors.append(factor)
            w=rng.normal(size=(h.shape[1],b)).astype(dtype)
            pre=(h@w)*factor;std=pre.std(axis=0)
            assert np.all(std>0);w/=std;pre=(h@w)*factor
            # Exact he+5 algorithm, using a different RNG from torch.
            ix=rng.integers(0,len(x),(b,5));sw=rng.exponential(size=(b,5)).astype(dtype)
            sw/=sw.sum(axis=1,keepdims=True)
            bias=-(pre[ix,np.arange(b)[:,None]]*sw).sum(axis=1)
            p[f'w{i}']=w;p[f'b{i}']=bias
            if i<3:
                p[f'act{i}']=np.ones(b,dtype=dtype)
                u=pre+bias;h=u*np.tanh(np.logaddexp(0,u))
        self.p=p

    def forward(self,x,training=False,rng=None,drop=.15):
        phase=2*np.pi*x[:,:,None]*self.p['frequency']+self.p['phase'];c=np.cos(phase)
        embedded=np.einsum('bdh,dhk->bdk',c,self.p['projection'])+self.p['offset']
        emb=np.concatenate([embedded.reshape(len(x),-1),x],axis=1)
        h=emb*self.p['scale'];cache=[]
        for i in range(3):
            u=(h@self.p[f'w{i}'])*self.factors[i]+self.p[f'b{i}']
            t=np.tanh(np.logaddexp(0,u));act=u*t;der=t+u*expit(u)*(1-t*t)
            y=u+(act-u)*self.p[f'act{i}']
            mask=((rng.random(y.shape)<1-drop)/(1-drop)).astype(y.dtype) if training and drop>0 else np.ones_like(y)
            cache.append((h,u,act,der,mask));h=y*mask
        pred=(h@self.p['w3'])*self.factors[3]+self.p['b3']
        return pred.ravel(),(x,phase,c,emb,h,cache)

    def gradients(self,x,y,rng=None,training=False,drop=.15):
        pred,cache=self.forward(x,training,rng,drop);loss,diff=self.loss_gradient(pred,y);delta=(diff/len(x))[:,None]
        x,phase,c,emb,h,cache=cache
        g={'w3':(h.T@delta)*self.factors[3],'b3':delta.sum(axis=0)}
        delta=(delta@self.p['w3'].T)*self.factors[3]
        for i in [2,1,0]:
            previous,u,act,der,mask=cache[i];delta=delta*mask
            g[f'act{i}']=(delta*(act-u)).sum(axis=0)
            delta=delta*(1+(der-1)*self.p[f'act{i}'])
            g[f'w{i}']=(previous.T@delta)*self.factors[i];g[f'b{i}']=delta.sum(axis=0)
            delta=(delta@self.p[f'w{i}'].T)*self.factors[i]
        g['scale']=(delta*emb).sum(axis=0);delta=delta*self.p['scale']
        de=delta[:,:3*self.dim].reshape(len(x),self.dim,3)
        g['projection']=np.einsum('bdh,bdk->dhk',c,de);g['offset']=de.sum(axis=0)
        dc=np.einsum('bdk,dhk->bdh',de,self.p['projection']);dp=-dc*np.sin(phase)
        g['frequency']=(2*np.pi*dp*x[:,:,None]).sum(axis=0);g['phase']=dp.sum(axis=0)
        return loss,g

    def loss_gradient(self,pred,y):
        err=pred-y;return float(np.mean(err*err)),2*err

    def validation_score(self,pred,y):return float(np.mean((pred-y)**2))

    def transform(self,x):
        z=(np.asarray(x,dtype=np.float32)-self.median)*self.inv_scale
        return (z/np.sqrt(1+(z/3)**2)).astype(np.float32)

    def fit(self,x,y,v,vy):
        x=np.asarray(x,dtype=np.float32)
        self.median=np.quantile(x,.5,axis=0).astype(np.float32)
        span=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
        span=np.where(span==0,np.ptp(x,axis=0)/2,span)
        self.inv_scale=np.divide(1,span,out=np.zeros_like(span),where=span!=0).astype(np.float32)
        x=self.transform(x);v=self.transform(v)
        y=np.asarray(y,dtype=np.float32);self.ym=float(y.mean());self.ys=float(y.std())
        self.low=float(y.min());self.high=float(y.max())
        assert self.ys>0
        y=(y-self.ym)/self.ys;vy=(np.asarray(vy,dtype=np.float32)-self.ym)/self.ys
        self.initialize(x);rng=np.random.default_rng(self.seed+1)
        m={k:np.zeros_like(p) for k,p in self.p.items()};s={k:np.zeros_like(p) for k,p in self.p.items()}
        batch=min(256,len(y));n_batches=len(y)//batch;step=0;best=np.inf;self.history=[];snapshots=[]
        low=(self.low-self.ym)/self.ys;high=(self.high-self.ym)/self.ys
        for epoch in range(self.epochs):
            order=rng.permutation(len(y))
            for j in range(n_batches):
                progress=step/(self.epochs*n_batches);lr=self.lr*coslog4(progress)
                sched=.5*(1+np.cos(np.pi*(max(1,2*progress)-1)))
                ix=order[j*batch:(j+1)*batch];_,g=self.gradients(x[ix],y[ix],rng,True,.15*sched);step+=1
                for k,p in self.p.items():
                    grad=g[k];m[k]=.9*m[k]+.1*grad;s[k]=.95*s[k]+.05*grad*grad
                    fac=6. if k=='scale' else (.1 if k.startswith(('b','act')) or k in ['frequency','phase','projection','offset'] else 1.)
                    # Archived OptimizerBase.step gets factored lr/wd, then
                    # multiplies the parameter's factors once more: square.
                    decay=0 if k.startswith('b') else self.wd*sched*fac**self.wd_factor_power
                    p*=1-lr*decay
                    p-=lr*fac*(m[k]/(1-.9**step))/(np.sqrt(s[k]/(1-.95**step))+1e-8)
            vp,_=self.forward(v);score=self.validation_score(np.clip(vp,low,high),vy);self.history.append(score)
            assert np.isfinite(score),(epoch,score)
            if score<=best:
                best=score;self.best_epoch=epoch+1;self.best_p={k:p.copy() for k,p in self.p.items()}
            if len(snapshots)<5 or score<snapshots[-1][0]:
                snapshots.append((score,epoch+1,{k:p.copy() for k,p in self.p.items()}))
                snapshots.sort(key=lambda t:t[0]);snapshots=snapshots[:5]
        self.snapshots=snapshots;self.p=self.best_p;return self

    def predict(self,x):
        p,_=self.forward(self.transform(x));return np.clip(self.ym+self.ys*p,self.low,self.high)

    def predict_arm(self,x,arm='best'):
        if arm=='best':return self.predict(x)
        if arm!='top5':raise ValueError(f'unknown checkpoint arm: {arm}')
        if len(getattr(self,'snapshots',()))!=5:raise ValueError('top5 requires exactly five checkpoints')
        current=self.p;out=[]
        try:
            for _,_,p in self.snapshots:self.p=p;out.append(self.predict(x))
        finally:
            self.p=current
        return np.mean(out,axis=0)


def gradient_check():
    rng=np.random.default_rng(9);x=rng.normal(size=(7,2));y=rng.normal(size=7)
    n=SourceNeural(width=4);n.initialize(x,np.float64);_,g=n.gradients(x,y);err=0
    for k,p in n.p.items():
        for idx in list(np.ndindex(p.shape))[:3]:
            old=p[idx];p[idx]=old+1e-6;a,_=n.gradients(x,y);p[idx]=old-1e-6;b,_=n.gradients(x,y);p[idx]=old
            err=max(err,abs((a-b)/2e-6-g[k][idx]))
    assert err<1e-6,err
    return {'max_absolute_gradient_error':err,'all_parameter_families_checked':list(n.p)}


if __name__=='__main__':print(gradient_check())
