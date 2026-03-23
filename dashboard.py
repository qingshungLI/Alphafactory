#!/usr/bin/env python3
"""
AlphaFactory Dashboard (v2 — with Strategy Lab)
Run: streamlit run /dev/shm/alphafactory/dashboard.py --server.port 8501 --server.address 0.0.0.0
"""
import json, os, numpy as np, pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

import os as _os
BASE = Path(_os.environ.get('ALPHAFACTORY_ROOT', '/dev/shm/alphafactory'))
VALIDATED = BASE / 'factors/validated'
ZOO = BASE / 'factors/zoo'
STRATEGY_LAB = VALIDATED / 'strategy_lab'

st.set_page_config(page_title='AlphaFactory', page_icon='\U0001f3ed', layout='wide')
st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#1e1e2e;color:#cdd6f4}
[data-testid="stSidebar"]{background:#181825}
h1,h2,h3{color:#cdd6f4}
.mbox{background:#313244;border-radius:8px;padding:12px;margin:4px 0}
.mval{font-size:1.6rem;font-weight:700}
.pos{color:#a6e3a1}.neg{color:#f38ba8}.neu{color:#cba6f7}
</style>""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    plot_bgcolor='#1e1e2e', paper_bgcolor='#1e1e2e',
    font=dict(color='#cdd6f4'),
    xaxis=dict(gridcolor='#313244'),
    yaxis=dict(gridcolor='#313244'),
    legend=dict(bgcolor='#313244'),
)


# =====================================================================
# Sharpe 分解工具函数
# =====================================================================

def compute_sharpe_decomp(nav_s: pd.Series) -> dict:
    """
    从 NAV 序列还原 Sharpe 计算的所有中间量.

    回测引擎公式:
        daily_rets = 每日组合收益 (含交易成本)
        ann_ret    = nav^(1/n_yr) - 1          (CAGR, 几何年化)
        ann_vol    = daily_rets.std() * sqrt(252)  (ddof=0)
        sharpe     = ann_ret / ann_vol

    本函数从已保存的 NAV 曲线反推上述各量, 用于 Dashboard 展示.
    注意: 从 NAV 做 pct_change 会有微小浮点差异, 但量级 <1e-6.
    """
    daily_ret = nav_s.pct_change().dropna()
    n_days = len(daily_ret)
    if n_days < 2:
        return {}

    n_yr = n_days / 252

    # 日收益率统计
    mean_d = float(daily_ret.mean())
    std_d = float(daily_ret.values.std())   # ddof=0, 与回测中 np.array.std() 一致
    std_d1 = float(daily_ret.std())          # ddof=1, 学术常用

    # 年化收益 (CAGR)
    cagr = float((nav_s.iloc[-1] / nav_s.iloc[0]) ** (1 / n_yr) - 1)

    # 年化波动率
    ann_vol = std_d * np.sqrt(252)
    ann_vol1 = std_d1 * np.sqrt(252)

    # Sharpe (回测代码公式: CAGR / ann_vol_ddof0)
    sharpe = cagr / (ann_vol + 1e-10)

    # 学术版 Sharpe: (mean / std) * sqrt(252)
    sharpe_arith = (mean_d / (std_d + 1e-10)) * np.sqrt(252)

    # 算术年化收益
    ann_ret_arith = mean_d * 252

    # Max Drawdown
    cummax = nav_s.cummax()
    max_dd = float(((nav_s - cummax) / (cummax + 1e-10)).min())

    return {
        'n_days': n_days, 'n_years': round(n_yr, 2),
        'start': str(nav_s.index[0].date()), 'end': str(nav_s.index[-1].date()),
        'nav_start': round(float(nav_s.iloc[0]), 4),
        'nav_end': round(float(nav_s.iloc[-1]), 4),
        'total_return': round(float(nav_s.iloc[-1] / nav_s.iloc[0] - 1), 4),
        'daily_mean': mean_d, 'daily_std_ddof0': std_d, 'daily_std_ddof1': std_d1,
        'daily_skew': round(float(daily_ret.skew()), 4),
        'daily_kurtosis': round(float(daily_ret.kurtosis()), 4),
        'pct_positive': round(float((daily_ret > 0).mean()), 4),
        'ann_ret_CAGR': cagr, 'ann_ret_arith': ann_ret_arith,
        'ann_vol_ddof0': ann_vol, 'ann_vol_ddof1': ann_vol1,
        'sharpe_CAGR': sharpe, 'sharpe_arith': sharpe_arith,
        'max_dd': max_dd,
    }


# =====================================================================
# 数据加载
# =====================================================================

@st.cache_data(ttl=30)
def load():
    d = {}
    for k, p in [('report', VALIDATED/'stage6_final_report.json'),
                 ('quality', VALIDATED/'mega_alpha_quality.json'),
                 ('whitelist', VALIDATED/'screened_whitelist.json'),
                 ('bt', VALIDATED/'backtest_metrics.json'),
                 ('ic_eval', BASE/'alphagen_ic_evaluation.json'),
                 ('sim_summary', VALIDATED/'stage7_sim_summary.json')]:
        if Path(p).exists(): d[k] = json.load(open(p))
    for name, fname in [('nav', 'nav_series.parquet'), ('mega', 'mega_alpha.parquet')]:
        if (VALIDATED/fname).exists():
            d[name] = pd.read_parquet(VALIDATED/fname)
    if (ZOO/'registry.json').exists():
        raw = json.load(open(ZOO/'registry.json'))
        d['registry'] = raw if isinstance(raw, list) else list(raw.values())
    sim_navs = {}
    for label, safe in [('Full Kelly Top30','full_kelly_top30'),
                        ('Half Kelly Top30','half_kelly_top30'),
                        ('Half Kelly Top50','half_kelly_top50')]:
        p = VALIDATED/('sim_nav_%s.parquet' % safe)
        if p.exists(): sim_navs[label] = pd.read_parquet(p)['nav']
    if sim_navs: d['sim_navs'] = sim_navs
    idx_csv = BASE / 'data/cache/per_stock_csv/SH000300.csv'
    if idx_csv.exists():
        idx_df = pd.read_csv(idx_csv)
        if 'date' in idx_df.columns and 'close' in idx_df.columns:
            idx_df['date'] = pd.to_datetime(idx_df['date'])
            idx_df = idx_df.sort_values('date')
            base = idx_df['close'].iloc[0]
            idx_df['nav'] = idx_df['close'] / base
            d['bench'] = idx_df[['date', 'nav']]
    return d


@st.cache_data(ttl=30)
def load_strategy_lab():
    lab = {}
    results_path = STRATEGY_LAB / 'strategy_lab_results.json'
    if results_path.exists():
        lab['summary'] = json.load(open(results_path))
        lab['results'] = lab['summary'].get('results', {})
        lab['period'] = lab['summary'].get('backtest_period', '2020-2025')
    else:
        lab['results'] = {}
    navs = {}
    if STRATEGY_LAB.exists():
        for f in sorted(STRATEGY_LAB.glob('nav_*.parquet')):
            try:
                s = pd.read_parquet(f)['nav']
                navs[f.stem] = s
            except Exception:
                pass
    lab['navs'] = navs
    bench_path = STRATEGY_LAB / 'bench_nav.parquet'
    if bench_path.exists():
        try: lab['bench'] = pd.read_parquet(bench_path)['nav']
        except Exception: pass
    return lab


d = load()
lab = load_strategy_lab()
rep = d.get('report', {})
bt = d.get('bt', rep.get('backtest', {}))
quality = d.get('quality', rep.get('mega_alpha', {}))
sim_sum = d.get('sim_summary', {})
lab_results = lab.get('results', {})

# Sidebar
st.sidebar.title('\U0001f3ed AlphaFactory')
st.sidebar.markdown('---')
fp = rep.get('factor_pool', {})
st.sidebar.markdown('**Pool** `%d total / %d screened`' % (fp.get('total',80), fp.get('screened',11)))
if lab_results:
    best_lab = max(lab_results.items(), key=lambda x: x[1].get('sharpe', 0))
    st.sidebar.markdown('**Best Strategy**')
    st.sidebar.markdown('`%s`' % best_lab[0])
    st.sidebar.markdown('Sharpe=**%.3f**  Ann=**%+.1f%%**' % (
        best_lab[1]['sharpe'], best_lab[1].get('annualized_return',0)*100))
if st.sidebar.button('\U0001f504 Refresh'):
    st.cache_data.clear(); st.rerun()

st.title('\U0001f3ed AlphaFactory - Quantitative Research Platform')
st.caption('Multi-channel factor mining \u2502 ICIR-weighted Mega-Alpha \u2502 Strategy Lab')
st.markdown('---')

# KPI Row
cols = st.columns(6)
if lab_results:
    best = max(lab_results.values(), key=lambda x: x.get('sharpe', 0))
    kpi_ann = best.get('annualized_return', 0)
    kpi_sharpe = best.get('sharpe', 0)
    kpi_dd = best.get('max_drawdown', 0)
else:
    kpi_ann = bt.get('annualized_return', 0)
    kpi_sharpe = bt.get('sharpe', 0)
    kpi_dd = bt.get('max_dd', 0)
kpis = [
    ('Best Ann Ret', '%+.1f%%'%(kpi_ann*100), 'pos' if kpi_ann>0 else 'neg'),
    ('Best Sharpe', '%.3f'%kpi_sharpe, 'pos' if kpi_sharpe>0.5 else 'neu'),
    ('Best Max DD', '%.1f%%'%(kpi_dd*100), 'neg'),
    ('Mega IC', '%+.4f'%quality.get('mean_IC',0), 'pos'),
    ('Strategies', '%d'%len(lab_results) if lab_results else '0', 'neu'),
    ('Factors', '%d'%len(d.get('registry',[])), 'neu'),
]
for col,(lbl,val,cls) in zip(cols,kpis):
    with col:
        st.markdown('<div class="mbox"><div style="font-size:.8rem;color:#a6adc8">%s</div>'
                    '<div class="mval %s">%s</div></div>'%(lbl,cls,val), unsafe_allow_html=True)

st.markdown('---')
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    '\U0001f9ea Strategy Lab','\U0001f4c8 Backtest','\U0001f52c Factors',
    '\U0001f30a Pool','\U0001f4b9 Simulation','\u2699 Status'])

# =====================================================================
# Tab 1: Strategy Lab
# =====================================================================
with tab1:
    if not lab_results:
        st.info('Strategy Lab 尚未运行。请执行:\n\n'
                '```\npython scripts/backtest/multi_strategy_backtest.py\n```')
    else:
        st.markdown('### \U0001f3c6 Strategy Leaderboard')
        rows = []
        for label, m in lab_results.items():
            sig = m.get('signal', 'mega_alpha')
            sig_short = 'MegaAlpha' if sig == 'mega_alpha' else sig.split('_')[-1][:10]
            freq_map = {'D':'Daily','W':'Weekly','BW':'Biweekly','M':'Monthly'}
            rows.append({
                'Strategy': label, 'Signal': sig_short,
                'Rebal': freq_map.get(m.get('rebal_freq','M'), m.get('rebal_freq','')),
                'TopK': m.get('topk', 30), 'Kelly': m.get('kelly', 1.0),
                'Ann Return': m.get('annualized_return', 0),
                'Sharpe': m.get('sharpe', 0),
                'Max DD': m.get('max_drawdown', 0),
                'Calmar': m.get('calmar', 0),
                'Avg TO': m.get('avg_turnover', 0),
                'Total Return': m.get('total_return', 0),
            })
        df_lb = pd.DataFrame(rows).sort_values('Sharpe', ascending=False).reset_index(drop=True)
        df_lb.index = df_lb.index + 1; df_lb.index.name = 'Rank'
        df_show = df_lb.copy()
        for c, fmt in [('Ann Return','%+.2f%%'),('Max DD','%.2f%%'),
                        ('Avg TO','%.1f%%'),('Total Return','%+.1f%%')]:
            df_show[c] = df_show[c].apply(lambda x: fmt%(x*100))
        df_show['Sharpe'] = df_show['Sharpe'].apply(lambda x: '%.3f'%x)
        df_show['Calmar'] = df_show['Calmar'].apply(lambda x: '%.2f'%x)
        st.dataframe(df_show, use_container_width=True, height=min(500, 40+len(df_show)*35))

        # NAV comparison
        st.markdown('### \U0001f4c8 NAV Curves — Top Strategies vs Benchmark')
        lab_navs = lab.get('navs', {})
        if lab_navs:
            top_labels = df_lb['Strategy'].head(6).tolist()
            palette = ['#cba6f7','#89b4fa','#a6e3a1','#fab387','#f9e2af','#f38ba8']
            fig_nav = go.Figure()
            # match nav files to top strategies
            matched = 0
            for nav_key, nav_s in lab_navs.items():
                for j, tl in enumerate(top_labels):
                    tl_safe = tl.lower().replace(' ','_').replace('\u2264','le').replace('%','pct')
                    if tl_safe in nav_key or nav_key[4:] == tl_safe:
                        fig_nav.add_trace(go.Scatter(
                            x=nav_s.index, y=nav_s.values, name=tl,
                            line=dict(color=palette[matched%len(palette)], width=2)))
                        matched += 1; break
            if matched == 0:
                for i,(nk,ns) in enumerate(list(lab_navs.items())[:6]):
                    fig_nav.add_trace(go.Scatter(
                        x=ns.index, y=ns.values, name=nk[:35],
                        line=dict(color=palette[i%len(palette)], width=2)))
            bench_s = lab.get('bench')
            if bench_s is not None:
                fig_nav.add_trace(go.Scatter(x=bench_s.index, y=bench_s.values,
                    name='CSI300', line=dict(color='#6c7086', width=1.8, dash='dot')))
            fig_nav.add_hline(y=1.0, line_dash='dot', line_color='#45475a')
            _nav_period = lab.get('period', '2020-2025')
            fig_nav.update_layout(title=f'Strategy NAV ({_nav_period})', height=420, **{
                **PLOTLY_LAYOUT, 'yaxis': {**PLOTLY_LAYOUT.get('yaxis',{}), 'title':'NAV'}})
            st.plotly_chart(fig_nav, use_container_width=True)

        # Heatmap
        mega_results = {k:v for k,v in lab_results.items()
                       if v.get('signal')=='mega_alpha' and v.get('kelly',1.0)>=1.0
                       and v.get('max_turnover',1.0)>=1.0}
        if len(mega_results) > 3:
            st.markdown('### \U0001f525 Sharpe Heatmap — Rebal Frequency \u00d7 TopK')
            freq_order = ['D','W','BW','M']
            freq_labels = {'D':'Daily','W':'Weekly','BW':'Biweekly','M':'Monthly'}
            topk_vals = sorted(set(v.get('topk',30) for v in mega_results.values()))
            freq_vals = [f for f in freq_order
                        if f in set(v.get('rebal_freq','M') for v in mega_results.values())]
            heat = []
            for f in freq_vals:
                row = []
                for t in topk_vals:
                    hits = [v for v in mega_results.values()
                            if v.get('rebal_freq')==f and v.get('topk')==t]
                    row.append(hits[0]['sharpe'] if hits else None)
                heat.append(row)
            fig_heat = go.Figure(go.Heatmap(
                z=heat, x=['Top %d'%t for t in topk_vals],
                y=[freq_labels.get(f,f) for f in freq_vals],
                colorscale='RdYlGn', zmid=0,
                text=[[('%.3f'%v if v else '') for v in r] for r in heat],
                texttemplate='%{text}', textfont=dict(size=14),
            ))
            fig_heat.update_layout(height=280, **PLOTLY_LAYOUT)
            st.plotly_chart(fig_heat, use_container_width=True)

        # Cost Impact bars
        bar_data = [v for v in mega_results.values() if v.get('topk')==30]
        if bar_data:
            st.markdown('### \U0001f4b0 Cost Impact — MegaAlpha Top30 by Rebal Frequency')
            freq_labels_full = {'D':'Daily','W':'Weekly','BW':'Biweekly','M':'Monthly'}
            df_bar = pd.DataFrame(bar_data)
            df_bar['Rebal'] = df_bar['rebal_freq'].map(freq_labels_full)
            df_bar = df_bar.sort_values('sharpe', ascending=True)
            ca, cb = st.columns(2)
            with ca:
                fig_b1 = go.Figure(go.Bar(
                    x=df_bar['sharpe'], y=df_bar['Rebal'], orientation='h',
                    marker_color=['#f38ba8' if s<0 else '#a6e3a1' for s in df_bar['sharpe']],
                    text=['%.3f'%s for s in df_bar['sharpe']], textposition='outside'))
                fig_b1.update_layout(title='Sharpe', height=250, **PLOTLY_LAYOUT)
                st.plotly_chart(fig_b1, use_container_width=True)
            with cb:
                fig_b2 = go.Figure(go.Bar(
                    x=df_bar['avg_turnover']*100, y=df_bar['Rebal'], orientation='h',
                    marker_color='#89b4fa',
                    text=['%.1f%%'%(t*100) for t in df_bar['avg_turnover']],
                    textposition='outside'))
                fig_b2.update_layout(title='Avg Turnover per Rebal', height=250, **PLOTLY_LAYOUT)
                st.plotly_chart(fig_b2, use_container_width=True)

        # Factor vs MegaAlpha
        factor_results = {k:v for k,v in lab_results.items()
                         if v.get('signal','').startswith('factor_')}
        if factor_results:
            st.markdown('### \U0001f52c Single Factor vs Mega-Alpha')
            cmp_rows = []
            mega_m = [v for v in mega_results.values()
                     if v.get('rebal_freq')=='M' and v.get('topk')==30]
            if mega_m:
                cmp_rows.append({'Signal':'MegaAlpha (combined)',
                    'Ann Return':'%+.2f%%'%(mega_m[0]['annualized_return']*100),
                    'Sharpe':'%.3f'%mega_m[0]['sharpe'],
                    'Max DD':'%.2f%%'%(mega_m[0]['max_drawdown']*100)})
            for k,v in factor_results.items():
                cmp_rows.append({'Signal':k,
                    'Ann Return':'%+.2f%%'%(v['annualized_return']*100),
                    'Sharpe':'%.3f'%v['sharpe'],
                    'Max DD':'%.2f%%'%(v['max_drawdown']*100)})
            st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True)

        # =============================================================
        # Sharpe Decomposition — 所有因子/策略的 Sharpe 计算细节
        # =============================================================
        st.markdown('### \U0001f52c Sharpe Ratio 分解 — 所有策略')
        st.caption(
            '逐策略拆解: **Sharpe = CAGR / (daily\\_std × √252)**\n\n'
            '公式来自 `multi_strategy_backtest.py` 第 185-186 行:\n'
            '`ann_vol = a.std() * sqrt(252)` (ddof=0), `sharpe = ann_ret / ann_vol`\n\n'
            '高收益低 Sharpe ⇒ 年化波动率极高 (如 Factor 9f0617ed: CAGR≈24%, Vol≈59%, Sharpe≈0.41)'
        )

        lab_navs = lab.get('navs', {})
        if lab_navs:
            decomp_rows = []
            for label_str, m in sorted(lab_results.items(),
                                        key=lambda x: x[1].get('sharpe', 0), reverse=True):
                safe = label_str.lower().replace(' ','_').replace('\u2264','le').replace('%','pct')
                # try to find matching NAV
                nav_s = None
                for nk, ns in lab_navs.items():
                    if safe in nk or nk[4:] == safe:
                        nav_s = ns
                        break
                if nav_s is None or len(nav_s) < 10:
                    continue
                dc = compute_sharpe_decomp(nav_s)
                if not dc:
                    continue

                # 同时记录回测引擎存储的值, 方便对比
                stored_sharpe = m.get('sharpe', 0)
                stored_ann = m.get('annualized_return', 0)
                stored_vol = m.get('volatility', 0)

                decomp_rows.append({
                    'Strategy': label_str,
                    'Period': f"{dc['start']} ~ {dc['end']}",
                    'Days': dc['n_days'],
                    'NAV End': dc['nav_end'],
                    'Total Ret': dc['total_return'],
                    'CAGR': dc['ann_ret_CAGR'],
                    'Arith Ann': dc['ann_ret_arith'],
                    'Ann Vol (ddof0)': dc['ann_vol_ddof0'],
                    'Sharpe (CAGR/Vol)': dc['sharpe_CAGR'],
                    'Sharpe (Arith)': dc['sharpe_arith'],
                    'Stored Sharpe': stored_sharpe,
                    'Daily Mean': dc['daily_mean'],
                    'Daily Std': dc['daily_std_ddof0'],
                    'Skew': dc['daily_skew'],
                    'Kurtosis': dc['daily_kurtosis'],
                    '% Win Days': dc['pct_positive'],
                    'Max DD': dc['max_dd'],
                })

            if decomp_rows:
                df_decomp = pd.DataFrame(decomp_rows)

                # ── 格式化显示表 ──
                df_disp = df_decomp.copy()
                for c, fmt in [
                    ('Total Ret',          lambda x: '%+.2f%%' % (x*100)),
                    ('CAGR',               lambda x: '%+.2f%%' % (x*100)),
                    ('Arith Ann',          lambda x: '%+.2f%%' % (x*100)),
                    ('Ann Vol (ddof0)',     lambda x: '%.2f%%' % (x*100)),
                    ('Sharpe (CAGR/Vol)',   lambda x: '%.3f' % x),
                    ('Sharpe (Arith)',      lambda x: '%.3f' % x),
                    ('Stored Sharpe',       lambda x: '%.3f' % x),
                    ('Daily Mean',          lambda x: '%+.6f' % x),
                    ('Daily Std',           lambda x: '%.6f' % x),
                    ('Skew',               lambda x: '%+.2f' % x),
                    ('Kurtosis',           lambda x: '%.2f' % x),
                    ('% Win Days',         lambda x: '%.1f%%' % (x*100)),
                    ('Max DD',             lambda x: '%.2f%%' % (x*100)),
                ]:
                    df_disp[c] = df_decomp[c].apply(fmt)
                st.dataframe(df_disp, use_container_width=True,
                             height=min(600, 40 + len(df_disp) * 35))

                # ── 收益-波动率散点 (带 Sharpe 等值线) ──
                st.markdown('### \U0001f4ca 收益-波动率散点 (气泡大小=|总收益|)')
                st.caption('虚线为 Sharpe 等值线; 绿=Sharpe>0.4, 黄=0~0.4, 红=负')

                fig_rv = go.Figure()
                colors_rv = ['#f38ba8' if s < 0 else ('#a6e3a1' if s > 0.4 else '#f9e2af')
                             for s in df_decomp['Sharpe (CAGR/Vol)']]
                fig_rv.add_trace(go.Scatter(
                    x=df_decomp['Ann Vol (ddof0)'] * 100,
                    y=df_decomp['CAGR'] * 100,
                    mode='markers+text',
                    text=[s[:20] for s in df_decomp['Strategy']],
                    textposition='top center',
                    textfont=dict(size=9),
                    marker=dict(
                        size=np.clip(df_decomp['Total Ret'].abs() * 15 + 6, 6, 40),
                        color=colors_rv, line=dict(width=1, color='#45475a'),
                    ),
                    hovertext=[
                        f"{r['Strategy']}<br>"
                        f"CAGR={r['CAGR']:+.2%}<br>"
                        f"Vol={r['Ann Vol (ddof0)']:.2%}<br>"
                        f"Sharpe={r['Sharpe (CAGR/Vol)']:.3f}<br>"
                        f"MaxDD={r['Max DD']:.2%}<br>"
                        f"Skew={r['Skew']:+.2f} Kurt={r['Kurtosis']:.1f}"
                        for _, r in df_decomp.iterrows()
                    ],
                    hoverinfo='text',
                    showlegend=False,
                ))
                # Sharpe iso-lines
                for sr_line in [0.25, 0.5, 1.0]:
                    vol_range = np.linspace(1, 80, 100)
                    fig_rv.add_trace(go.Scatter(
                        x=vol_range, y=vol_range * sr_line,
                        mode='lines', name=f'Sharpe={sr_line}',
                        line=dict(color='#585b70', width=1, dash='dash'),
                        showlegend=True,
                    ))
                fig_rv.update_layout(
                    height=450,
                    xaxis_title='年化波动率 Ann Vol (%)',
                    yaxis_title='年化收益 CAGR (%)',
                    **PLOTLY_LAYOUT)
                st.plotly_chart(fig_rv, use_container_width=True)

                # ── 收益 vs 波动率 分解柱状图 ──
                st.markdown('### \U0001f4c9 收益 vs 波动率 分解柱状图 (Top 10)')
                df_top = df_decomp.head(10).copy()
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(
                    y=df_top['Strategy'], x=df_top['CAGR']*100,
                    name='CAGR (%)', orientation='h',
                    marker_color='#a6e3a1',
                    text=['%+.1f%%'%(v*100) for v in df_top['CAGR']],
                    textposition='outside'))
                fig_bar.add_trace(go.Bar(
                    y=df_top['Strategy'], x=df_top['Ann Vol (ddof0)']*100,
                    name='Ann Vol (%)', orientation='h',
                    marker_color='#f38ba8', opacity=0.7,
                    text=['%.1f%%'%(v*100) for v in df_top['Ann Vol (ddof0)']],
                    textposition='outside'))
                fig_bar.update_layout(
                    barmode='group', height=max(300, 35*len(df_top)),
                    xaxis_title='%', **PLOTLY_LAYOUT)
                st.plotly_chart(fig_bar, use_container_width=True)

                # ── Sharpe 公式对比柱状图: CAGR版 vs 算术版 ──
                st.markdown('### \u2696\ufe0f Sharpe 公式对比: CAGR版 vs 算术版')
                st.caption(
                    '回测引擎 = CAGR / Vol (几何年化); '
                    '学术版 = (daily\\_mean / daily\\_std) × √252 (算术年化)\n\n'
                    '两者在高波动策略上可能差异显著'
                )
                df_cmp = df_decomp.head(12).copy()
                fig_cmp = go.Figure()
                fig_cmp.add_trace(go.Bar(
                    y=df_cmp['Strategy'], x=df_cmp['Sharpe (CAGR/Vol)'],
                    name='Sharpe (CAGR/Vol) — 回测引擎', orientation='h',
                    marker_color='#cba6f7',
                    text=['%.3f'%v for v in df_cmp['Sharpe (CAGR/Vol)']],
                    textposition='outside'))
                fig_cmp.add_trace(go.Bar(
                    y=df_cmp['Strategy'], x=df_cmp['Sharpe (Arith)'],
                    name='Sharpe (Arith) — 学术版', orientation='h',
                    marker_color='#89b4fa', opacity=0.7,
                    text=['%.3f'%v for v in df_cmp['Sharpe (Arith)']],
                    textposition='outside'))
                fig_cmp.update_layout(
                    barmode='group', height=max(320, 35*len(df_cmp)),
                    xaxis_title='Sharpe Ratio', **PLOTLY_LAYOUT)
                st.plotly_chart(fig_cmp, use_container_width=True)

# =====================================================================
# Tab 2: Backtest (Original Qlib)
# =====================================================================
with tab2:
    nav_df = d.get('nav')
    if nav_df is not None and not nav_df.empty:
        nav = nav_df['nav'] if 'nav' in nav_df.columns else nav_df.iloc[:,0]
        roll_max = nav.cummax()
        dd = (nav - roll_max) / (roll_max.replace(0, np.nan))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=nav.index, y=nav.values, name='Mega-Alpha Top30',
            line=dict(color='#cba6f7',width=2), fill='tozeroy',
            fillcolor='rgba(203,166,247,0.08)'))
        fig.add_hline(y=1.0, line_dash='dot', line_color='#6c7086')
        bench = d.get('bench')
        if bench is not None and not bench.empty:
            bdf = bench.copy()
            bdf = bdf[(bdf['date']>=nav.index.min())&(bdf['date']<=nav.index.max())]
            fig.add_trace(go.Scatter(x=bdf['date'], y=bdf['nav'], name='CSI300',
                line=dict(color='#6c7086', width=1.8, dash='dot')))
        fig.update_layout(title='Net Value (Qlib TopkDropout)', height=350, **{
            **PLOTLY_LAYOUT, 'yaxis': {**PLOTLY_LAYOUT.get('yaxis',{}), 'title':'NAV'}})
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=dd.index, y=dd.values*100, name='Drawdown',
            line=dict(color='#f38ba8',width=1.5), fill='tozeroy',
            fillcolor='rgba(243,139,168,0.1)'))
        fig_dd.update_layout(title='Drawdown (%)', height=200, **PLOTLY_LAYOUT)
        ca, cb = st.columns([3,1])
        with ca:
            st.plotly_chart(fig, use_container_width=True)
            st.plotly_chart(fig_dd, use_container_width=True)
        with cb:
            st.markdown('### Metrics')
            for k,v in [('Total Ret','%+.2f%%'%(bt.get('total_return',0)*100)),
                ('Ann Ret','%+.2f%%'%(bt.get('annualized_return',0)*100)),
                ('Vol','%.2f%%'%(bt.get('volatility',0)*100)),
                ('Sharpe','%.3f'%bt.get('sharpe',0)),
                ('Max DD','%.2f%%'%(bt.get('max_dd',0)*100)),
                ('Top-N','30 stocks'),('Cost','0.05%+0.15%/side')]:
                st.markdown('**%s**: %s'%(k,v))
    else:
        st.info('Run export_dashboard_data.py first.')

# Tab 3: Factors
with tab3:
    # ---- Merge all factor sources into one master table ----
    wl = d.get('whitelist', [])
    registry = d.get('registry', [])
    ch_colors = {'channel_b':'#89b4fa','channel_c':'#a6e3a1',
                 'channel_d':'#fab387','channel_llm':'#f9e2af'}

    df_all = None
    if wl or registry:
        # Build from whitelist (higher quality fields)
        if wl:
            df_wl = pd.DataFrame(wl)
            # Normalise column names (whitelist uses uppercase)
            df_wl.columns = [c.lower() for c in df_wl.columns]
            if 'factor_id' not in df_wl.columns and 'id' in df_wl.columns:
                df_wl.rename(columns={'id':'factor_id'}, inplace=True)
        else:
            df_wl = pd.DataFrame()

        # Build from registry (may have more factors)
        if registry:
            df_reg = pd.DataFrame(registry)
            df_reg.columns = [c.lower() for c in df_reg.columns]
            if 'factor_id' not in df_reg.columns and 'id' in df_reg.columns:
                df_reg.rename(columns={'id':'factor_id'}, inplace=True)
        else:
            df_reg = pd.DataFrame()

        # Merge: whitelist takes priority, fill missing from registry
        if not df_wl.empty and not df_reg.empty:
            wl_ids = set(df_wl['factor_id']) if 'factor_id' in df_wl.columns else set()
            extra = df_reg[~df_reg['factor_id'].isin(wl_ids)] if 'factor_id' in df_reg.columns else pd.DataFrame()
            df_all = pd.concat([df_wl, extra], ignore_index=True)
        elif not df_wl.empty:
            df_all = df_wl
        else:
            df_all = df_reg

        # Ensure icir column exists
        if 'icir' not in df_all.columns and 'ICIR' in df_all.columns:
            df_all.rename(columns={'ICIR':'icir'}, inplace=True)
        if 'mean_ic' not in df_all.columns and 'mean_IC' in df_all.columns:
            df_all.rename(columns={'mean_IC':'mean_ic'}, inplace=True)

        # ---- Core fix: |ICIR| and direction ----
        if 'icir' in df_all.columns:
            df_all['icir'] = pd.to_numeric(df_all['icir'], errors='coerce')
            df_all['abs_icir'] = df_all['icir'].abs()
            df_all['direction'] = df_all['icir'].apply(lambda x: '做多 \u2191' if x >= 0 else '反转 \u2193')
        if 'mean_ic' in df_all.columns:
            df_all['mean_ic'] = pd.to_numeric(df_all['mean_ic'], errors='coerce')
            df_all['abs_ic'] = df_all['mean_ic'].abs()

    if df_all is not None and not df_all.empty and 'icir' in df_all.columns:
        # ---- Top section: |ICIR| bar chart + |IC| vs |ICIR| scatter ----
        df_plot = df_all.dropna(subset=['icir']).copy()
        df_plot = df_plot.sort_values('abs_icir', ascending=True)  # ascending for horizontal bar

        st.markdown('### \U0001f4ca Factor Strength Ranking (|ICIR|, signal-adjusted)')
        st.caption('负 ICIR 因子已反转方向 — 柱形图显示绝对有效强度，标签标注原始方向')

        ca, cb = st.columns(2)
        with ca:
            # |ICIR| bar chart — color by channel, label includes direction
            colors = [ch_colors.get(c, '#cba6f7') for c in df_plot.get('channel', ['unknown']*len(df_plot))]
            labels = []
            for _, row in df_plot.iterrows():
                fid = str(row.get('factor_id', ''))[-12:]
                arrow = '\u2191' if row.get('icir', 0) >= 0 else '\u2193'
                labels.append(f'{fid} {arrow}')
            bar_texts = ['%.4f' % v for v in df_plot['abs_icir']]
            fig_b = go.Figure(go.Bar(
                x=df_plot['abs_icir'], y=labels,
                orientation='h', marker_color=colors,
                text=bar_texts, textposition='outside'))
            n_factors = len(df_plot)
            fig_b.update_layout(
                title='|ICIR| Ranking (\u2191=long, \u2193=reversed)',
                height=max(350, 28 * n_factors),
                **PLOTLY_LAYOUT)
            st.plotly_chart(fig_b, use_container_width=True)

        with cb:
            # Scatter: |IC| vs |ICIR|, size by abs_icir
            if 'abs_ic' in df_plot.columns:
                marker_colors = [ch_colors.get(c, '#cba6f7') for c in df_plot.get('channel', ['unknown']*len(df_plot))]
                hover_texts = []
                for _, row in df_plot.iterrows():
                    fid = str(row.get('factor_id', ''))[-12:]
                    d_str = row.get('direction', '')
                    expr = str(row.get('expression', ''))[:60]
                    hover_texts.append(f'{fid}<br>{d_str}<br>IC={row["mean_ic"]:+.4f}<br>ICIR={row["icir"]:+.4f}<br>{expr}')
                fig_sc = go.Figure(go.Scatter(
                    x=df_plot['abs_ic'], y=df_plot['abs_icir'],
                    mode='markers+text',
                    text=df_plot['factor_id'].str[-8:],
                    hovertext=hover_texts, hoverinfo='text',
                    textposition='top center',
                    marker=dict(size=12, color=marker_colors,
                        symbol=['circle' if ic >= 0 else 'diamond' for ic in df_plot['icir']],
                        line=dict(width=1, color='#45475a'))))
                fig_sc.update_layout(title='|IC| vs |ICIR| (\u25cf=long, \u25c6=reversed)', height=max(350, 28*n_factors), **{
                    **PLOTLY_LAYOUT,
                    'xaxis': {**PLOTLY_LAYOUT.get('xaxis',{}), 'title':'|mean IC|'},
                    'yaxis': {**PLOTLY_LAYOUT.get('yaxis',{}), 'title':'|ICIR|'}})
                st.plotly_chart(fig_sc, use_container_width=True)

        # ---- Full factor table with expressions ----
        st.markdown('### \U0001f4d1 All Factors & Expressions')
        df_table = df_all.sort_values('abs_icir', ascending=False).reset_index(drop=True)
        df_table.index = df_table.index + 1
        df_table.index.name = 'Rank'

        # Select columns to display
        table_cols = []
        for c in ['factor_id', 'channel', 'direction', 'mean_ic', 'icir', 'abs_icir', 'expression']:
            if c in df_table.columns:
                table_cols.append(c)
        df_show = df_table[table_cols].copy()

        # Rename for display
        col_rename = {'factor_id':'Factor ID', 'channel':'Channel', 'direction':'Direction',
                      'mean_ic':'Raw IC', 'icir':'Raw ICIR', 'abs_icir':'|ICIR|',
                      'expression':'Expression'}
        df_show.rename(columns={c: col_rename.get(c, c) for c in df_show.columns}, inplace=True)

        fmt = {}
        if 'Raw IC' in df_show.columns: fmt['Raw IC'] = '{:+.4f}'
        if 'Raw ICIR' in df_show.columns: fmt['Raw ICIR'] = '{:+.4f}'
        if '|ICIR|' in df_show.columns: fmt['|ICIR|'] = '{:.4f}'
        st.dataframe(df_show.style.format(fmt), use_container_width=True,
                     height=min(800, 40 + len(df_show) * 35))

        # ---- Channel breakdown ----
        if 'channel' in df_all.columns:
            st.markdown('### \U0001f3af Channel Summary')
            ch_summary = df_all.groupby('channel').agg(
                count=('icir', 'size'),
                mean_abs_icir=('abs_icir', 'mean'),
                max_abs_icir=('abs_icir', 'max'),
                pct_reversed=('icir', lambda x: (x < 0).mean() * 100)
            ).round(4).sort_values('mean_abs_icir', ascending=False)
            ch_summary.columns = ['Count', 'Mean |ICIR|', 'Max |ICIR|', '% Reversed']
            st.dataframe(ch_summary.style.format({
                'Mean |ICIR|':'{:.4f}', 'Max |ICIR|':'{:.4f}', '% Reversed':'{:.1f}%'}),
                use_container_width=True)
    else:
        st.info('No factor data found. Check screened_whitelist.json or registry.json.')

# Tab 4: Pool
with tab4:
    registry = d.get('registry',[])
    if registry:
        df_r = pd.DataFrame(registry)
        # Normalise column names
        df_r.columns = [c.lower() for c in df_r.columns]
        if 'factor_id' not in df_r.columns and 'id' in df_r.columns:
            df_r.rename(columns={'id':'factor_id'}, inplace=True)
        if 'icir' in df_r.columns:
            df_r['icir'] = pd.to_numeric(df_r['icir'], errors='coerce')
            df_r['abs_icir'] = df_r['icir'].abs()
            df_r['direction'] = df_r['icir'].apply(lambda x: '做多 \u2191' if x >= 0 else '反转 \u2193')
        channels = df_r['channel'].value_counts() if 'channel' in df_r.columns else pd.Series(dtype=int)
        ca, cb = st.columns([1,2])
        with ca:
            if not channels.empty:
                fig_pie = go.Figure(go.Pie(labels=channels.index, values=channels.values, hole=0.4,
                    marker=dict(colors=['#89b4fa','#a6e3a1','#fab387','#f38ba8','#f9e2af'])))
                fig_pie.update_layout(title='By Channel', height=280, **PLOTLY_LAYOUT)
                st.plotly_chart(fig_pie, use_container_width=True)
            st.metric('Total', len(df_r))
            for ch,cnt in channels.items(): st.metric(ch, int(cnt))
        with cb:
            cols_show = ['factor_id']
            if 'channel' in df_r.columns: cols_show.append('channel')
            if 'direction' in df_r.columns: cols_show.append('direction')
            if 'abs_icir' in df_r.columns: cols_show.append('abs_icir')
            for c in ['icir','mean_ic','test_ic','status']:
                if c in df_r.columns and c not in cols_show: cols_show.append(c)
            if 'expression' in df_r.columns: cols_show.append('expression')
            top = df_r.nlargest(20,'abs_icir') if 'abs_icir' in df_r.columns else (
                df_r.nlargest(20,'icir') if 'icir' in df_r.columns else df_r.head(20))
            st.markdown('**Top 20 Factors (by |ICIR|)**')
            st.dataframe(top[cols_show], use_container_width=True)
    else:
        st.info('Factor pool empty.')

# Tab 5: Simulation
with tab5:
    st.markdown('### Stage 7 - Simulation Results')
    sim_navs = d.get('sim_navs', {})
    if sim_navs:
        colors_sim = {'Full Kelly Top30':'#cba6f7','Half Kelly Top30':'#89b4fa','Half Kelly Top50':'#a6e3a1'}
        fig_sim = go.Figure()
        for label, nav_s in sim_navs.items():
            fig_sim.add_trace(go.Scatter(x=nav_s.index, y=nav_s.values, name=label,
                line=dict(color=colors_sim.get(label,'#cdd6f4'), width=2)))
        fig_sim.add_hline(y=1.0, line_dash='dot', line_color='#6c7086')
        fig_sim.update_layout(title='Simulation NAV', height=380, **{
            **PLOTLY_LAYOUT, 'yaxis': {**PLOTLY_LAYOUT.get('yaxis',{}), 'title':'NAV'}})
        st.plotly_chart(fig_sim, use_container_width=True)
        if sim_sum:
            rows = []
            for label, m in sim_sum.items():
                rows.append({'Config':label,
                    'Ann Ret':'%+.2f%%'%(m['annualized_return']*100),
                    'Sharpe':'%.3f'%m['sharpe'],
                    'Max DD':'%.2f%%'%(m['max_drawdown']*100),
                    'Turnover':'%.1f%%'%(m['avg_turnover']*100),
                    'Kelly':m['kelly'], 'Top-N':m['top_n']})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info('Run trading/sim_runner.py first.')

# Tab 6: Status
with tab6:
    st.markdown('### System Status')
    ca, cb = st.columns(2)
    with ca:
        if rep: st.json(rep)
        else: st.info('No report found.')
    with cb:
        st.markdown('### File Inventory')
        for p in [VALIDATED/'mega_alpha.parquet', VALIDATED/'pred.pkl',
                  VALIDATED/'nav_series.parquet', VALIDATED/'backtest_metrics.json',
                  VALIDATED/'screened_whitelist.json',
                  STRATEGY_LAB/'strategy_lab_results.json']:
            exists = Path(p).exists()
            sz = '%.1fMB'%(os.path.getsize(p)/1e6) if exists else '-'
            st.markdown('%s `%s` %s'%('\u2705' if exists else '\u274c', Path(p).name, sz))