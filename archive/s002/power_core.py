"""Pure power-head transforms and persistence copied into this version. No upstream snapshots or previous package entry points are used."""
import numpy as np
from source_neural import SourceNeural
IRON=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp',
      'hot_air_temp','all_quality','coal_rate','air_press_ratio','lower_press_diff','hot_air_press',
      'air_speed','cold_air_press','furnace_top_press']

def features(train,query,pt):
    coal=query.coal_rate.to_numpy(float);quality=query.all_quality.to_numpy(float)
    ccq=((coal-train.coal_rate.mean())/train.coal_rate.std(ddof=0))*((quality-train.all_quality.mean())/train.all_quality.std(ddof=0))
    return np.column_stack([query[IRON+['spout_no']].to_numpy(float),coal*quality,
                            coal*query.consumption.to_numpy(float),ccq,np.log(pt)])

def coupling(tr,pt,pi):
    yi=tr.tap_iron.to_numpy(float)**.1;yt=tr.tap_time_len.to_numpy(float)**.3
    ei=yi-pi**.1;et=yt-pt**.3
    coef=float(np.clip(np.cov(ei,et,ddof=0)[0,1]/np.var(et),0,(.1/.3)*yi.mean()/yt.mean()))
    centers=tr.assign(ytime=yt).groupby('spout_no').ytime.mean().to_dict()
    y=yi-coef*(yt-tr.spout_no.map(centers).to_numpy(float))
    return y,coef,centers

def _parameter_layout(dim,width):
    """The actual float32-training parameter layout in the accepted CPU runtime."""
    layout={'frequency':(dim,16),'phase':(dim,16),'projection':(dim,16,3),
            'offset':(dim,3),'scale':(4*dim,)}
    for i in range(4):
        layout[f'w{i}']=(4*dim if i==0 else width,width if i<3 else 1)
        layout[f'b{i}']=(width if i<3 else 1,)
        if i<3:layout[f'act{i}']=(width,)
    # NumPy float64 initialization factors make biases float64. Never cast
    # these or weights during persistence: scalar promotion affects results.
    return {key:(shape,np.dtype('float64' if key.startswith('b') else 'float32'))
            for key,shape in layout.items()}

def _check_array(arrays,key,shape,dtype):
    if key not in arrays:raise ValueError(f'missing checkpoint array: {key}')
    value=arrays[key]
    if not isinstance(value,np.ndarray) or value.shape!=shape or value.dtype!=np.dtype(dtype):
        raise ValueError(f'checkpoint array shape/dtype mismatch: {key}')
    if not value.size or not np.isfinite(value).all():
        raise ValueError(f'checkpoint array must be nonempty and finite: {key}')
    return value

def _validate_archive(arrays):
    count=_check_array(arrays,'snapshot_count',(1,),'int64')
    if count[0]!=5:raise ValueError('checkpoint archive requires exactly five snapshots')
    config=_check_array(arrays,'config',(5,),'int64')
    seed,width,epochs,dim,best=map(int,config)
    if seed<0 or width<=0 or dim<=0 or epochs<5 or not 1<=best<=epochs:
        raise ValueError('invalid checkpoint config or best epoch')
    version=_check_array(arrays,'schema_version',(1,),'int64')
    if version[0]!=1:raise ValueError('unsupported checkpoint schema version')
    optimizer=_check_array(arrays,'optimizer',(3,),'float64')
    if optimizer[0]<=0 or np.any(optimizer[1:]<0):
        raise ValueError('invalid checkpoint optimizer config')
    _check_array(arrays,'median',(dim,),'float32')
    inv_scale=_check_array(arrays,'inv_scale',(dim,),'float32')
    if np.any(inv_scale<0):raise ValueError('invalid checkpoint transform scale')
    factors=_check_array(arrays,'factors',(4,),'float64')
    if np.any(factors<=0):raise ValueError('invalid checkpoint factors')
    target=_check_array(arrays,'target',(4,),'float64')
    ym,ys,low,high=target
    if ys<=0 or not low<=ym<=high or not low<high:
        raise ValueError('invalid checkpoint target transform')
    scores=_check_array(arrays,'snapshot_scores',(5,),'float64')
    snapshot_epochs=_check_array(arrays,'snapshot_epochs',(5,),'int64')
    if np.any(scores<0):raise ValueError('invalid checkpoint snapshot scores')
    if np.any(snapshot_epochs<1) or np.any(snapshot_epochs>epochs) or len(set(snapshot_epochs))!=5:
        raise ValueError('invalid checkpoint snapshot epoch range or duplicates')
    # Stable score sorting retains chronological order when scores tie.
    if not np.array_equal(np.lexsort((snapshot_epochs,scores)),np.arange(5)):
        raise ValueError('checkpoint snapshots must be in stable score order')
    layout=_parameter_layout(dim,width)
    expected={'schema_version','snapshot_count','config','optimizer','median','inv_scale',
              'factors','target','snapshot_scores','snapshot_epochs'}
    expected.update(f'p_{key}' for key in layout)
    expected.update(f'snapshot_{i}_{key}' for i in range(5) for key in layout)
    if set(arrays)!=expected:
        raise ValueError(f'checkpoint parameter schema mismatch; missing={sorted(expected-set(arrays))}, '
                         f'extra={sorted(set(arrays)-expected)}')
    for key,(shape,dtype) in layout.items():
        _check_array(arrays,f'p_{key}',shape,dtype)
        for i in range(5):_check_array(arrays,f'snapshot_{i}_{key}',shape,dtype)
    return config,optimizer,layout

def save_model(n,path):
    snapshots=getattr(n,'snapshots',None)
    if snapshots is None or len(snapshots)!=5:
        raise ValueError('checkpoint model requires exactly five snapshots')
    arrays={f'p_{key}':value for key,value in n.p.items()}
    arrays.update(schema_version=np.array([1]),snapshot_count=np.array([len(snapshots)]),
                  median=n.median,inv_scale=n.inv_scale,factors=np.array(n.factors),
                  target=np.array([n.ym,n.ys,n.low,n.high]),
                  config=np.array([n.seed,n.width,n.epochs,n.dim,n.best_epoch]),
                  optimizer=np.array([n.lr,n.wd,n.wd_factor_power]),
                  snapshot_scores=np.array([entry[0] for entry in snapshots]),
                  snapshot_epochs=np.array([entry[1] for entry in snapshots]))
    for i,(_,_,parameters) in enumerate(snapshots):
        arrays.update({f'snapshot_{i}_{key}':value for key,value in parameters.items()})
    _validate_archive(arrays)
    np.savez_compressed(path,**arrays)

def load_model(path):
    with np.load(path,allow_pickle=False) as archive:
        if len(archive.files)!=len(set(archive.files)):
            raise ValueError('duplicate checkpoint archive keys')
        arrays={key:archive[key].copy() for key in archive.files}
    config,optimizer,layout=_validate_archive(arrays)
    seed,width,epochs,dim,best=map(int,config)
    lr,wd,wd_factor_power=optimizer.tolist()
    n=SourceNeural(seed=seed,width=width,epochs=epochs,lr=lr,wd=wd,wd_factor_power=wd_factor_power)
    n.dim=dim;n.best_epoch=best
    n.p={key:arrays[f'p_{key}'] for key in layout};n.best_p=n.p
    n.snapshots=[(float(arrays['snapshot_scores'][i]),int(arrays['snapshot_epochs'][i]),
                  {key:arrays[f'snapshot_{i}_{key}'] for key in layout}) for i in range(5)]
    # Preserve numpy.float64 scalar factors. Python floats are weak
    # scalars under NumPy 2, changing float32 multiplication promotion.
    n.median=arrays['median'];n.inv_scale=arrays['inv_scale'];n.factors=list(arrays['factors'])
    n.ym,n.ys,n.low,n.high=arrays['target'].tolist()
    return n

def predict_branch(models,tr,q,qt,coef,centers,arm='best'):
    # Every query uses fixed training transforms and its own public fields only.
    if arm not in ('best','top5'):raise ValueError(f'unknown checkpoint arm: {arm}')
    if not len(models):raise ValueError('checkpoint member ensemble cannot be empty')
    if arm=='top5' and len(models)!=3:raise ValueError('top5 branch requires exactly three member models')
    values=[]
    for i in range(len(q)):
        row=q.iloc[[i]];x=features(tr,row,qt[i:i+1])
        if arm=='best':z=np.mean([n.predict(x)[0] for n in models])
        else:z=np.mean([n.predict_arm(x,'top5')[0] for n in models])
        restored=z+coef*(qt[i]**.3-centers[int(row.spout_no.iloc[0])])
        values.append(max(restored,1e-8)**10)
    return np.asarray(values)

