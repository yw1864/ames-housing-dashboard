from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ROOT=Path(__file__).resolve().parent/'data'
st.set_page_config(page_title='Ames Housing Analytics',layout='wide')
@st.cache_data
def read(task,name): return pd.read_csv(ROOT/task/(name+'.csv'))
def table(df): st.dataframe(df,hide_index=True,use_container_width=True)
def chart(fig): st.plotly_chart(fig,use_container_width=True)
def image(task,name): st.image(str(ROOT/task/name),use_container_width=True)
def bar(df,x,y,color=None):
    chart(px.bar(df,x=x,y=y,color=color,barmode='group',template='plotly_white'))
metrics=read('C','overall_metrics')
models=metrics.model.tolist()
st.sidebar.title('TEAM 09 | RUTGERS')
page=st.sidebar.radio('Research navigation',['Overview','Task A · Data','Task B · Models','Task C · Diagnostics','Robustness','AI Integration','Conclusion'])
st.sidebar.caption('Graduate Regression Analysis · Development results only')
st.title('Ames Housing Analytics')
st.caption('House Price Prediction: Feature Information, Model Complexity, and Reliability')
if page=='Overview':
    for c,(k,v) in zip(st.columns(4),[('Housing sales','1,460'),('Development','1,168'),('Reserved holdout','292'),('Models','5')]): c.metric(k,v)
    st.header('Research question')
    st.write('Does adding complementary housing information improve prediction more than increasing model flexibility?')
    st.write('80/20 split · Five fixed development folds · Seed 2026 · Natural log of SalePrice')
    st.subheader('Development OOF performance')
    metric=st.radio('Metric',['log_RMSE','MAE_USD','MAPE_pct'],horizontal=True)
    bar(metrics,'model',metric)
    st.info('Expanded OLS reduces log-RMSE substantially relative to baseline. GAM has the lowest observed error, but its paired interval versus expanded OLS includes zero.')
elif page=='Task A · Data':
    st.header('Data understanding and baseline')
    st.write('79 original predictors; baseline: GrLivArea, OverallQual, HouseAge (YrSold − YearBuilt). Training-fold preprocessing and development-only exploration.')
    options={'Missing values':'cell_8_1.png','Price distribution and log transformation':'cell_13_2.png','Core feature relationships':'cell_14_1.png','Baseline diagnostics':'cell_17_0.png','Same-dimension alternatives':'cell_21_1.png','Neighborhood':'cell_23_3.png','Numerical relationships':'cell_30_0.png','Conditional core relationships':'cell_32_1.png','Candidate relationships':'cell_34_1.png','Core ablation':'cell_36_3.png','Interactions':'cell_38_1.png','Categorical residual patterns':'cell_40_1.png'}
    choice=st.selectbox('Explore original Task A figures',list(options)); image('A',options[choice])
    st.caption('Supplementary A8a/A8b analyses are retrospective development checks.')
elif page=='Task B · Models':
    st.header('Feature selection and model comparison')
    d=read('B','Model_Size_Results'); fig=px.line(d,x='total_variables',y='mean_fold_log_RMSE',error_y='standard_error',markers=True,hover_data=['added_variable']); fig.add_vline(x=8,line_dash='dash'); chart(fig)
    st.write('One-standard-error rule selects eight predictors: GrLivArea, OverallQual, HouseAge, Neighborhood, OverallCond, GarageCars, BsmtExposure, MSZoning.')
    metric=st.radio('Metric',['log_RMSE','MAE_USD','MAPE_pct'],horizontal=True); bar(metrics,'model',metric); table(metrics.round(4))
    st.caption('Fixed eight-predictor comparisons are conditional on development-set selection; nested selection evaluates the full procedure separately.')
    table(read('C','nested_metrics').round(4))
elif page=='Task C · Diagnostics':
    st.header('Model diagnostics and interpretation')
    model=st.selectbox('Select model',models,index=models.index('GAM'))
    d=read('B','oof_predictions').query('model == @model').copy(); d['log_residual']=d.actual_log_price-d.predicted_log_price
    m=metrics.query('model == @model').iloc[0]; a,b,c=st.columns(3); a.metric('Log-RMSE',f'{m.log_RMSE:.4f}'); b.metric('MAE',f'${m.MAE_USD:,.0f}'); c.metric('MAPE',f'{m.MAPE_pct:.2f}%')
    t1,t2,t3,t4=st.tabs(['Residuals & calibration','Price groups','Neighborhoods','Feature stability'])
    with t1:
        a,b=st.columns(2)
        with a:
            f=px.scatter(d,x='predicted_log_price',y='log_residual',hover_data=['Id'],opacity=.5); f.add_hline(y=0,line_dash='dash'); chart(f)
        with b:
            g=read('C','calibration_bins').query('model == @model'); f=px.line(g,x='mean_predicted',y='mean_actual',markers=True,hover_data=['n']); lo=min(g.mean_predicted.min(),g.mean_actual.min()); hi=max(g.mean_predicted.max(),g.mean_actual.max()); f.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],name='Ideal',line=dict(dash='dash'))); chart(f)
        st.caption('Calibration bins are based on predicted prices. Grouping by actual prices can induce regression-to-the-mean patterns.')
    with t2:
        metric=st.radio('Price-group metric',['MAE_USD','MAPE_pct','log_RMSE'],horizontal=True); g=read('C','actual_price_groups'); bar(g,'price_group',metric,'model'); table(g.query('model == @model').round(3)); st.caption('Absolute dollar error and relative error answer different questions.'); table(read('C','prediction_accuracy_coverage').round(2))
    with t3:
        g=read('C','neighborhood_oof_errors').query('model == @model'); metric=st.radio('Neighborhood metric',['MAE_USD','MAPE_pct','log_RMSE'],horizontal=True); chart(px.bar(g.sort_values(metric),x='Neighborhood',y=metric,hover_data=['n'])); st.caption('OOF subgroup errors do not establish performance in unseen neighborhoods; see Robustness for LONO.')
    with t4:
        bar(read('C','selection_frequency'),'predictor','folds_selected'); st.write('BsmtExposure was not selected in any of the five nested folds.'); table(read('C','categorical_level_counts')); image('C','C7_numeric_coefficient_stability.png')
    with st.expander('All original Task C figures'):
        names=sorted(p.name for p in (ROOT/'C').glob('*.png')); image('C',st.selectbox('Figure',names))
elif page=='Robustness':
    st.header('Uncertainty and generalization')
    metric=st.radio('Bootstrap metric',['log_RMSE','MAE_USD'],horizontal=True); d=read('C','bootstrap_original').query('metric == @metric'); f=go.Figure(go.Scatter(x=d.difference,y=d.comparison,mode='markers',error_x=dict(type='data',symmetric=False,array=d.upper_95-d.difference,arrayminus=d.difference-d.lower_95))); f.add_vline(x=0,line_dash='dash'); f.update_layout(title='Paired bootstrap: 95% intervals'); chart(f)
    st.write('Expanded OLS versus GAM: both intervals include zero. This does not establish equivalence.')
    st.subheader('Leave-one-neighborhood-out'); bar(read('C','lono_pooled'),'model',metric); table(read('C','lono_pooled').round(4))
    st.write('Removing Neighborhood improves expanded OLS under LONO; performance depends on the validation setting.')
    st.subheader('Drop-one analysis'); d=read('C','drop_one'); bar(d,'removed','delta_'+metric); table(d.round(4))
    st.subheader('Sensitivity scenarios'); table(read('C','robustness_metrics').round(4))
elif page=='AI Integration':
    st.header('Human–AI research workflow')
    st.write('Generate → Question → Cross-review → Refine → Interpret')
    table(pd.DataFrame({'Initial analysis / question':['Model ranking','Dollar errors','Actual-price groups','Categorical interpretation','Random cross-validation'],'Refinement':['Paired bootstrap uncertainty','Compare log and relative errors','Predicted-price calibration','Check sample counts and selection stability','Leave-one-neighborhood-out validation']}))
    st.write('ChatGPT and Claude supported iterative coding, review and interpretation. Team members questioned assumptions and revised the analysis rather than accepting initial outputs uncritically.')
else:
    st.header('Findings and limitations')
    st.write('• Complementary housing features produced the larger observed improvement in development OOF error.\n\n• GAM led the point estimates across the reported sensitivity scenarios, but the original paired interval versus expanded OLS includes zero.\n\n• Neighborhood information is useful in random CV but does not automatically generalize to unseen neighborhoods.\n\n• Feature selection and rare categories require caution; association is not causation.')
    st.warning('Fixed-feature OOF results are conditional on selection. The reserved holdout is not reported here. Nested selection and LONO address distinct validation questions.')
    table(metrics.round(4))
