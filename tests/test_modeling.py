import pandas as pd
from aesthetic_lab.modeling import run_adjusted_analysis

def test_adjusted_analysis_writes_results(tmp_path):
    n=30
    feat=pd.DataFrame({'image_id':[f'i{i}' for i in range(n)],'mean_luma':[i%15 + (i//15)*2 for i in range(n)],'edge_density':[float(i%7) for i in range(n)]})
    meta=pd.DataFrame({'image_id':feat.image_id,'aesthetic':['A']*15+['B']*15,'platform':['Pinterest']*n,'image_type':['photo']*n,'people':['no']*n,'natural_objects':['yes']*n,'space_type':['outdoor']*n})
    fp=tmp_path/'features.csv'; mp=tmp_path/'meta.csv'; out=tmp_path/'out'
    feat.to_csv(fp,index=False); meta.to_csv(mp,index=False)
    report=run_adjusted_analysis(str(fp),str(mp),str(out),min_n=20)
    assert report['n_joined_images']==30
    assert (out/'adjusted_feature_models.csv').exists()
    assert (out/'adjusted_models.html').exists()

def test_pairwise_contrasts_include_ci_and_fdr(tmp_path):
    n=48
    ids=[f'x{i}' for i in range(n)]
    aesthetics=['A']*16+['B']*16+['C']*16
    feat=pd.DataFrame({'image_id':ids,'mean_luma':[10]*16+[20]*16+[30]*16,
                       'edge_density':[i%5 for i in range(n)]})
    meta=pd.DataFrame({'image_id':ids,'aesthetic':aesthetics,
                       'platform':['Pinterest','Tumblr']*24})
    fp=tmp_path/'features.csv'; mp=tmp_path/'meta.csv'; out=tmp_path/'out'
    feat.to_csv(fp,index=False); meta.to_csv(mp,index=False)
    report=run_adjusted_analysis(str(fp),str(mp),str(out),covariates=['platform'],min_n=20)
    pairs=pd.read_csv(out/'adjusted_pairwise_contrasts.csv')
    assert len(pairs)==6
    assert {'ci95_low','ci95_high','q_BH_within_feature','q_BH_all_contrasts'} <= set(pairs.columns)
    assert report['pairwise_contrasts']==6
    assert (pairs['ci95_low'] <= pairs['ci95_high']).all()

def test_stratified_bootstrap_writes_intervals(tmp_path):
    from aesthetic_lab.modeling import run_bootstrap_sensitivity
    n=40; ids=[f'b{i}' for i in range(n)]
    feat=pd.DataFrame({'image_id':ids,'mean_luma':[10+i%4 for i in range(20)]+[20+i%4 for i in range(20)]})
    meta=pd.DataFrame({'image_id':ids,'aesthetic':['A']*20+['B']*20,
                       'platform':['Pinterest','Tumblr']*20})
    fp=tmp_path/'features.csv'; mp=tmp_path/'meta.csv'; out=tmp_path/'boot'
    feat.to_csv(fp,index=False); meta.to_csv(mp,index=False)
    report=run_bootstrap_sensitivity(str(fp),str(mp),str(out),['platform'],n_boot=50,seed=7,min_n=20)
    result=pd.read_csv(out/'bootstrap_pairwise_contrasts.csv')
    assert report['n_boot']==50
    assert len(result)==1
    assert result.iloc[0]['status']=='ok'
    assert result.iloc[0]['bootstrap_ci95_low'] <= result.iloc[0]['bootstrap_ci95_high']
