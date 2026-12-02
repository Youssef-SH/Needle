"""Run with PYTHONPATH=src uv run python -m needle.experiment."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from .data import load_raw, prepare_transactions
from .features import build_features, temporal_masks, FEATURE_SETS, BEHAVIORAL_FEATURES
from .modeling import Model, SEARCH, SEED
from .evaluation import metrics, select_threshold, seen_pairs
from .explanation import explain


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot_results(output, search, feature_results, results, y, scores, thresholds, selected, subgroups, categories):
    figures = output / 'figures'
    labels = {'logistic_E3': 'Logistic Regression E3', 'lightgbm_E3': 'LightGBM E3',
              'forest_E3': 'Random Forest E3', 'dummy': 'Dummy'}
    for kind in ['pr', 'roc']:
        fig, ax = plt.subplots(figsize=(7,5))
        for name, score in scores.items():
            if kind == 'pr':
                if name == 'dummy':
                    continue
                precision, recall, _ = precision_recall_curve(y, score)
                ax.step(recall, precision, where='post', label=f'{labels.get(name, name)} AP={results[name]["average_precision"]:.3f}')
            else:
                fpr, tpr, _ = roc_curve(y, score)
                ax.plot(fpr,tpr,label=f'{labels.get(name, name)} ROC-AUC={results[name]["roc_auc"]:.3f}')
        if kind == 'pr':
            ax.axhline(y.mean(), ls='--', color='grey', label=f'Dummy / prevalence (AP={y.mean():.3f})')
            ax.set(xlabel='Recall',ylabel='Precision')
        else:
            ax.plot([0,1],[0,1],ls='--',color='grey'); ax.set(xlabel='False positive rate',ylabel='Recall')
        ax.legend(fontsize=7); ax.set_title('Temporal test: frozen models'); fig.tight_layout()
        fig.savefig(figures / f'01_{kind}_curves.png',dpi=150); plt.close(fig)
    best = pd.DataFrame(search).groupby('family').average_precision.max()
    best.index = best.index.map({'forest': 'Random Forest', 'logistic': 'Logistic Regression', 'lightgbm': 'LightGBM'})
    best.plot.bar(figsize=(7,4),color='#326a91',rot=0); plt.ylabel('Validation Average Precision')
    plt.tight_layout(); plt.savefig(figures/'02_model_comparison.png',dpi=150); plt.close()
    pd.DataFrame(feature_results).set_index('configuration').average_precision.plot.bar(figsize=(7,4),rot=0,color='#326a91')
    plt.ylabel('Validation Average Precision'); plt.tight_layout(); plt.savefig(figures/'03_feature_comparison.png',dpi=150); plt.close()
    m = results[selected]; matrix=np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]])
    fig, ax=plt.subplots(figsize=(5,4)); ax.imshow(matrix,cmap='Blues')
    for i in range(2):
        for j in range(2): ax.text(j,i,f'{matrix[i,j]:,}',ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted class',ylabel='Actual class',title=f'Test: {selected}')
    fig.tight_layout(); fig.savefig(figures/'04_confusion_matrix.png',dpi=150); plt.close(fig)
    subset=pd.DataFrame(subgroups); subset=subset[subset.model==selected].set_index('group')
    subset.index = subset.index.map({'seen': 'Seen in training', 'unseen': 'Unseen in training'})
    subset[['average_precision','recall','precision']].plot.bar(figsize=(7,4),rot=0)
    plt.ylim(0,1.05); plt.title('Customer-merchant pairs seen / unseen in training'); plt.tight_layout()
    plt.savefig(figures/'05_pair_generalization.png',dpi=150); plt.close()
    categories.set_index('category')[['fp','fn']].plot.barh(figsize=(9,6))
    plt.title('Category errors: selected model'); plt.tight_layout()
    plt.savefig(figures/'06_category_errors.png',dpi=150); plt.close()
    pred=scores[selected]>=thresholds[selected]
    fig, ax=plt.subplots(figsize=(7,4))
    for name,mask in [('FP',(y==0)&pred),('FN',(y==1)&~pred)]:
        ax.hist(scores[selected][mask],bins=np.linspace(0,1,21),alpha=.6,label=f'{name} n={mask.sum()}')
    ax.axvline(thresholds[selected],ls='--',color='black',label='Validation threshold')
    ax.set(xlabel='Uncalibrated score',ylabel='Transactions'); ax.legend(); fig.tight_layout()
    fig.savefig(figures/'07_error_scores.png',dpi=150); plt.close(fig)


def run(root, output, threads=4):
    start=time.time()
    output.mkdir(parents=True,exist_ok=True); (output/'figures').mkdir(exist_ok=True)
    # Readers must reject partial output if any subsequent operation fails.
    write_json(output/'execution.json', {'completed': False})
    artifacts=root/'artifacts/ml'; artifacts.mkdir(parents=True,exist_ok=True)
    raw_paths=sorted((root/'data/raw').glob('*.csv'))
    hashes={p.name:digest(p) for p in raw_paths}
    prepared=prepare_transactions(load_raw(root/'data/raw/bs140513_032310.csv'))
    frame=build_features(prepared); del prepared
    masks=temporal_masks(frame)
    train=frame.loc[masks['train']]; valid=frame.loc[masks['validation']]
    ytrain=train.fraud; yvalid=valid.fraud
    partition_info={name:dict(n=int(mask.sum()),fraud=int(frame.loc[mask,'fraud'].sum()),
                              legitimate=int(mask.sum()-frame.loc[mask,'fraud'].sum()),
                              prevalence=float(frame.loc[mask,'fraud'].mean())) for name,mask in masks.items()}
    write_json(output/'partitions.json',partition_info)
    frame[list(BEHAVIORAL_FEATURES)].isna().groupby(np.select(list(masks.values()),list(masks),default='other')).mean().to_csv(output/'feature_missingness.csv')
    search=[]; best_models={}; best_params={}; best_ap={}
    dummy=Model('dummy',FEATURE_SETS['E3'],threads=threads).fit(train,ytrain)
    for family, configs in SEARCH.items():
        for number,params in enumerate(configs):
            stamp=time.time()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                model=Model(family,FEATURE_SETS['E3'],params,threads).fit(train,ytrain,valid,yvalid)
            score=model.score(valid); ap=float(average_precision_score(yvalid,score))
            threshold=select_threshold(yvalid,score)
            row=dict(family=family,candidate=number,parameters=json.dumps(params,sort_keys=True),
                     rounds=model.rounds,seconds=round(time.time()-stamp,2),threshold=threshold,
                     convergence_warnings=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)],
                     **metrics(yvalid,score,threshold))
            search.append(row); pd.DataFrame(search).to_csv(output/'validation_search.csv',index=False)
            print(f'{family} {number+1}/{len(configs)} validation AP={ap:.6f} ({row["seconds"]}s)',flush=True)
            if ap>best_ap.get(family,-1):
                best_ap[family]=ap; best_models[family]=model; best_params[family]=params
    family=max(best_ap,key=best_ap.get)
    controlled_rounds=best_models[family].rounds
    feature_models={}; feature_results=[]; thresholds={}
    for configuration,columns in FEATURE_SETS.items():
        if configuration=='E3':
            model=best_models[family]
        else:
            # Same boosting iterations as selected E3, no per-feature early-stopping tuning.
            model=Model(family,columns,best_params[family],threads).fit(train,ytrain,rounds=controlled_rounds)
        scores=model.score(valid); threshold=select_threshold(yvalid,scores)
        row=dict(configuration=configuration,threshold=threshold,**metrics(yvalid,scores,threshold))
        feature_results.append(row); feature_models[configuration]=model; thresholds[configuration]=threshold
        print(f'{configuration} {family} validation AP={row["average_precision"]:.6f}',flush=True)
    selected=max(feature_results,key=lambda row:row['average_precision'])['configuration']
    non_id=max([r for r in feature_results if r['configuration'] in ('E1','E2','E3')], key=lambda r:r['average_precision'])['configuration']
    comparators={**feature_models,**{f'{f}_E3':m for f,m in best_models.items() if f != family},'dummy':dummy}
    for name,model in comparators.items():
        if name not in thresholds: thresholds[name]=select_threshold(yvalid,model.score(valid))
    manifest=dict(seed=SEED,partitions={'train':[0,119],'validation':[120,143],'test':[144,179]},
                  family=family,parameters=best_params[family],boosting_rounds=controlled_rounds,
                  selected_configuration=selected,selected_columns=FEATURE_SETS[selected],
                  selected_threshold=thresholds[selected],best_non_id_configuration=non_id,
                  thresholds=thresholds,comparators=list(comparators),search=SEARCH,
                  history_policy='All earlier observed steps, excluding same step and labels; windows [t-w,t)',
                  refit_policy='No train+validation refit; retain training-only fitted models',
                  selection='Family/E1-E5 by validation AP; thresholds by validation F1, highest threshold breaks ties',
                  raw_sha256=hashes,versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','lightgbm','shap']},
                  implementation_sha256={p.name:digest(p) for p in (root/'src/needle').glob('*.py')})
    write_json(output/'frozen_selection.json',manifest)
    freeze_digest=digest(output/'frozen_selection.json')
    pd.DataFrame(feature_results).to_csv(output/'validation_features.csv',index=False)
    joblib.dump({'model':feature_models[selected],'threshold':thresholds[selected], 'manifest':manifest},artifacts/'selected_model.joblib')
    joblib.dump(comparators,artifacts/'comparators.joblib',compress=3)
    print('Model decisions frozen; starting temporal test evaluation.',flush=True)
    test=frame.loc[masks['test']]; ytest=test.fraud.to_numpy()
    known=seen_pairs(train,test)
    results={}; subgroup_rows=[]; test_scores={}
    predictions=pd.DataFrame({'row_id':test.index,'step':test.step.to_numpy(),'fraud':ytest,'seen_pair':known})
    for name,model in comparators.items():
        scores=model.score(test); test_scores[name]=scores
        results[name]=metrics(ytest,scores,thresholds[name])
        predictions[name]=scores
        for group,mask in [('seen',known),('unseen',~known)]:
            subgroup_rows.append(dict(model=name,group=group,**metrics(ytest[mask],scores[mask],thresholds[name])))
    write_json(output/'test_results.json',results)
    pd.DataFrame(subgroup_rows).to_csv(output/'pair_generalization.csv',index=False)
    categories=[]
    score=test_scores[selected]; prediction=score>=thresholds[selected]
    for category in sorted(test.category.unique()):
        mask=test.category.eq(category).to_numpy()
        categories.append(dict(category=category,**metrics(ytest[mask],score[mask],thresholds[selected])))
    categories=pd.DataFrame(categories); categories.to_csv(output/'category_metrics.csv',index=False)
    errors=test[['step','customer','merchant','category','amount','fraud',*BEHAVIORAL_FEATURES]].copy()
    errors['score']=score; errors['prediction']=prediction; errors['seen_pair']=known
    errors=errors.loc[prediction!=ytest]
    errors.to_csv(output/'errors.csv',index_label='row_id')
    predictions.to_csv(artifacts/'test_predictions.csv.gz',index=False)
    plot_results(output,search,feature_results,results,ytest,test_scores,thresholds,selected,subgroup_rows,categories)
    explain(feature_models[selected],test,ytest,score,thresholds[selected],output)
    assert digest(output/'frozen_selection.json')==freeze_digest
    assert hashes=={p.name:digest(p) for p in raw_paths}
    write_json(output/'execution.json',dict(seconds=round(time.time()-start,2),
               frozen_selection_sha256=freeze_digest,raw_files_unchanged=True,threads=threads,
               completed=True,
               output_sha256={str(p.relative_to(output)): digest(p)
                              for p in sorted(output.rglob('*'))
                              if p.is_file() and p.name != 'execution.json'},
               artifact_sha256={p.name: digest(p) for p in sorted(artifacts.glob('*')) if p.is_file()}))
    print(json.dumps(dict(selected=selected,family=family,threshold=thresholds[selected],test=results[selected]),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=None); parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args(); root=args.root.resolve()
    with threadpool_limits(limits=args.threads):
        run(root,(args.output or root/'reports/ml').resolve(),args.threads)


if __name__=='__main__': main()
