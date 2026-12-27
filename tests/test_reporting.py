import pandas as pd
from aesthetic_lab.reporting import build_research_report


def test_report_handles_missing_optional_outputs(tmp_path):
    src=tmp_path/'source'; out=tmp_path/'report'; src.mkdir()
    pd.DataFrame({'image_id':['a','b'],'mean_luma':[.2,.8]}).to_csv(src/'image_features.csv',index=False)
    result=build_research_report(str(src),str(out))
    assert (out/'research_report.html').exists()
    assert 'features' in result['available_outputs']
    assert any('adjusted_feature_models' in w for w in result['warnings'])


def test_report_creates_pairwise_plot(tmp_path):
    src=tmp_path/'source'; out=tmp_path/'report'; src.mkdir()
    pd.DataFrame({'feature':['mean_luma'],'status':['ok'],'n':[40],'aesthetic_p':[.01],
                  'residual_sd':[2.0]}).to_csv(src/'adjusted_feature_models.csv',index=False)
    pd.DataFrame({'feature':['mean_luma'],'aesthetic_a':['A'],'aesthetic_b':['B'],
                  'difference_a_minus_b':[1.0],'ci95_low':[.2],'ci95_high':[1.8],
                  'p_value':[.01],'status':['ok']}).to_csv(src/'adjusted_pairwise_contrasts.csv',index=False)
    build_research_report(str(src),str(out))
    assert (out/'pairwise_forest.png').exists()
    pairs=pd.read_csv(out/'report_pairwise_effects.csv')
    assert abs(pairs.loc[0,'standardized_difference_residual_sd']-.5)<1e-9
