"""Five-seed LSTM-AE retraining; saves best weights, histories, and MAE arrays.

Run via `python -m src.experiments.phase6.multiseed_train`. Requires TensorFlow.
Each seed has an isolated directory; frozen Exp04 artifacts are never touched.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def recon_mae(model, sequences, batch_size: int) -> np.ndarray:
    output=np.empty(len(sequences),dtype=np.float64)
    for i in range(0,len(sequences),batch_size):
        batch=np.asarray(sequences[i:i+batch_size],dtype=np.float32)
        reconstructed=model.predict(batch,batch_size=batch_size,verbose=0)
        output[i:i+len(batch)] = np.mean(np.abs(batch-reconstructed),axis=(1,2))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for s in ('train','validation','test'):
        parser.add_argument(f'--{s}',type=Path,required=True)
    parser.add_argument('--seeds',default='11,23,42,57,101')
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--patience',type=int,default=10)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    seeds=[int(v) for v in args.seeds.split(',')]
    if len(set(seeds))!=len(seeds) or not seeds:
        parser.error('Seeds must be nonempty and distinct')
    if args.epochs < 1 or args.patience<1 or args.batch_size<1:
        parser.error('epochs, patience and batch-size must be positive')
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f'Output directory must be new or empty: {output}')

    import tensorflow as tf  # lazy import: label auditing does not require TF
    from src.modeling.architecture.autoencoder import LSTMAutoencoder
    paths={s:getattr(args,s).resolve() for s in ('train','validation','test')}
    data={s:np.load(p,mmap_mode='r',allow_pickle=False) for s,p in paths.items()}
    for s,arr in data.items():
        if arr.ndim!=3 or arr.shape[1:]!=(60,7) or len(arr)==0:
            raise ValueError(f'{s}: expected nonempty (N,60,7)')
        if not np.isfinite(arr).all():
            raise ValueError(f'{s}: nonfinite features')
    output.mkdir(parents=True,exist_ok=True)
    base_manifest={'seeds':seeds,'hyperparameters':{
        'hidden_units':128,'latent_dim':32,'dropout':0.10,
        'optimizer':'Adam','learning_rate':0.001,'loss':'MAE',
        'batch_size':args.batch_size,'max_epochs':args.epochs,
        'early_stopping_patience':args.patience},
        'tensorflow':tf.__version__,'numpy':np.__version__,
        'source':'Fresh training using src.modeling.architecture.autoencoder',
        'input_sha256':{s:sha256(p) for s,p in paths.items()},
        'warning':'Do not compare different labeling protocols as if metrics shared ground truth.'}
    (output/'run_manifest.json').write_text(json.dumps(base_manifest,indent=2),encoding='utf-8')
    summaries=[]
    for seed in seeds:
        folder=output/f'seed_{seed}'
        folder.mkdir(exist_ok=False)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        model=LSTMAutoencoder(hidden_units=128,latent_dim=32,dropout=0.10,
                              sequence_length=60,feature_count=7)
        model(tf.convert_to_tensor(np.asarray(data['train'][:1]),dtype=tf.float32))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                      loss=tf.keras.losses.MeanAbsoluteError())
        cp=tf.keras.callbacks.ModelCheckpoint(
            str(folder/'best.weights.h5'),monitor='val_loss',mode='min',
            save_best_only=True,save_weights_only=True)
        es=tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',mode='min',patience=args.patience,restore_best_weights=True)
        start=time.perf_counter()
        h=model.fit(data['train'],data['train'],
                    validation_data=(data['validation'],data['validation']),
                    epochs=args.epochs,batch_size=args.batch_size,
                    callbacks=[cp,es],shuffle=True,verbose=2)
        duration=time.perf_counter()-start
        history={k:[float(v) for v in values] for k,values in h.history.items()}
        (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        best_epoch=int(np.argmin(history['val_loss']))+1
        model.load_weights(str(folder/'best.weights.h5'))
        for split, arr in data.items():
            np.save(folder/f'{split}_mae.npy',recon_mae(model,arr,args.batch_size))
        summary={'seed':seed,'best_epoch':best_epoch,
                 'best_validation_loss':min(history['val_loss']),
                 'epochs_executed':len(history['val_loss']),
                 'elapsed_seconds':duration,
                 'best_checkpoint_sha256':sha256(folder/'best.weights.h5')}
        summaries.append(summary)
        (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (output/'all_seeds_summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    print(json.dumps(summaries,indent=2))

if __name__=='__main__':
    main()
