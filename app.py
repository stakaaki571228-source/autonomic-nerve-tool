"""
自律神経データ解析ツール (Streamlit版)
"""
import io
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import streamlit as st

plt.rcParams['font.family'] = ['Meiryo', 'Yu Gothic', 'MS Gothic', 'sans-serif']

st.set_page_config(page_title='自律神経データ解析ツール', layout='wide')
st.title('自律神経データ解析ツール')

# ── セッション初期化 ──────────────────────────────────────────────────────────
for key, val in [('df_raw', None), ('df_work', None),
                 ('removed_mask', None), ('results', None)]:
    if key not in st.session_state:
        st.session_state[key] = val


# ── ユーティリティ ─────────────────────────────────────────────────────────────

def ts_to_str(ts: float) -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime('%H:%M:%S')
    except Exception:
        return str(ts)


def apply_df(df: pd.DataFrame):
    for col in ['TIMESTAMP', 'HR', 'PPI', 'ACCELERATION',
                'FLAG', 'ERROR', 'HF', 'LF', 'TP', 'LF/HF', 'D-SCORE', 'LnHF']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df['RRI'] = 60000.0 / df['HR']
    df['FLAG'] = df['FLAG'].fillna(0)
    st.session_state.df_raw = df
    st.session_state.df_work = df.copy()
    st.session_state.removed_mask = None
    st.session_state.results = None


def get_segments(df: pd.DataFrame):
    flag_rows = df[df['FLAG'] != 0].sort_values('TIMESTAMP')
    if len(flag_rows) == 0:
        return []
    entries = list(zip(flag_rows['FLAG'], flag_rows['TIMESTAMP']))
    segs = []
    for i, (fv, t0) in enumerate(entries):
        t1 = entries[i + 1][1] if i + 1 < len(entries) else df['TIMESTAMP'].max()
        seg = df[(df['TIMESTAMP'] >= t0) & (df['TIMESTAMP'] < t1)].copy()
        segs.append((int(fv), float(t0), float(t1), seg))
    return segs


def make_window(mode: str, t0: float, t1: float, win: int):
    half = win / 2
    mid = (t0 + t1) / 2
    if mode == 'first':
        return t0, min(t0 + win, t1), f'最初 {win}秒'
    elif mode == 'middle':
        return max(t0, mid - half), min(t1, mid + half), f'中間 {win}秒'
    elif mode == 'last':
        return max(t0, t1 - win), t1, f'最後 {win}秒'
    else:
        return t0, t1, '全体'


# ── ① データ読み込み ──────────────────────────────────────────────────────────
st.header('① データ読み込み')
col1, col2 = st.columns(2)

with col1:
    st.subheader('Excelファイルから')
    uploaded = st.file_uploader('Sheet2 を含む .xlsx を選択', type=['xlsx', 'xls'])
    if uploaded and st.button('読み込む', key='btn_load_file'):
        try:
            df = pd.read_excel(uploaded, sheet_name='Sheet2', engine='openpyxl')
            apply_df(df)
            st.success(f'読み込み完了: {len(df):,} 行')
        except Exception as e:
            st.error(str(e))

with col2:
    st.subheader('クリップボード貼り付け')
    pasted = st.text_area('ExcelでコピーしたデータをここにCtrl+Vで貼り付け',
                          height=120, placeholder='ヘッダー行を含めて貼り付けてください')
    if st.button('貼り付けデータを読み込む', key='btn_load_clip'):
        if pasted.strip():
            try:
                df = pd.read_csv(io.StringIO(pasted), sep='\t', engine='python')
                apply_df(df)
                st.success(f'読み込み完了: {len(df):,} 行')
            except Exception as e:
                st.error(str(e))
        else:
            st.warning('データが貼り付けられていません')

if st.session_state.df_raw is not None:
    df_raw = st.session_state.df_raw
    hr = df_raw['HR'].dropna()
    st.caption(
        f'総行数: {len(df_raw):,}　|　FLAG数: {int((df_raw["FLAG"] != 0).sum())}　|　'
        f'HR: {hr.min():.1f}〜{hr.max():.1f} bpm　|　平均: {hr.mean():.1f} bpm'
    )
    preview_cols = [c for c in ['TIMESTAMP', 'HR', 'PPI', 'RRI', 'ACCELERATION', 'FLAG', 'ERROR']
                    if c in df_raw.columns]
    st.dataframe(df_raw[preview_cols].head(30), use_container_width=True)

st.divider()

# ── ② ノイズ除去 ──────────────────────────────────────────────────────────────
st.header('② HR ノイズ除去')

c1, c2, c3, c4 = st.columns(4)
hr_min = c1.number_input('HR 下限値 (bpm)', value=40.0, step=1.0)
hr_max = c2.number_input('HR 上限値 (bpm)', value=200.0, step=1.0)
use_std = c3.checkbox('標準偏差フィルタ', value=True)
std_n   = c4.number_input('× std', value=3.0, step=0.5, min_value=0.5,
                           disabled=not use_std)

do_interp = st.checkbox('除去した点を線形補間で埋める（行を削除せずNaN→補間）')
show_graph = st.checkbox('ノイズ除去後にグラフを表示')

btn_col1, btn_col2 = st.columns([1, 5])
run_denoise = btn_col1.button('ノイズ除去 実行')
btn_col2.button('元データに戻す', on_click=lambda: (
    st.session_state.update({'df_work': st.session_state.df_raw.copy() if st.session_state.df_raw is not None else None,
                              'removed_mask': None})
))

if run_denoise:
    if st.session_state.df_raw is None:
        st.warning('先にデータを読み込んでください')
    else:
        df = st.session_state.df_raw.copy()
        hr = df['HR']
        mask = (hr >= hr_min) & (hr <= hr_max)
        if use_std:
            valid = hr[mask]
            mu, sd = valid.mean(), valid.std()
            mask = mask & (hr >= mu - std_n * sd) & (hr <= mu + std_n * sd)
        removed = int((~mask).sum())
        st.session_state.removed_mask = ~mask
        if do_interp:
            df.loc[~mask, 'HR'] = np.nan
            df['HR'] = df['HR'].interpolate(method='linear').bfill().ffill()
            df['RRI'] = 60000.0 / df['HR']
            st.session_state.df_work = df
        else:
            st.session_state.df_work = df[mask].reset_index(drop=True)
        st.success(f'除去: {removed} 件 / 元データ {len(df):,} 件 / 残存 {len(st.session_state.df_work):,} 件')

# グラフ
if show_graph and st.session_state.df_raw is not None:
    df_raw = st.session_state.df_raw
    df_work = st.session_state.df_work
    removed_mask = st.session_state.removed_mask

    times_raw = pd.to_datetime(df_raw['TIMESTAMP'], unit='s')
    flag_rows = df_raw[df_raw['FLAG'] != 0].sort_values('TIMESTAMP')

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times_raw, df_raw['HR'], color='#bbbbbb', linewidth=0.8, alpha=0.7, label='元データ')
    if removed_mask is not None:
        rm = df_raw[removed_mask]
        ax.scatter(pd.to_datetime(rm['TIMESTAMP'], unit='s'), rm['HR'],
                   color='red', marker='x', s=40, linewidths=1.2, zorder=5,
                   label=f'除去点 ({int(removed_mask.sum())}件)')
    if df_work is not None:
        ax.plot(pd.to_datetime(df_work['TIMESTAMP'], unit='s'), df_work['HR'],
                color='#2176ae', linewidth=1.2, label='除去後 HR')
    for _, row in flag_rows.iterrows():
        t = pd.to_datetime(row['TIMESTAMP'], unit='s')
        ax.axvline(x=t, color='#e07b00', linewidth=1.5, linestyle='--', alpha=0.85)
        ax.text(t, 1.01, f" FLAG {int(row['FLAG'])}", color='#e07b00',
                fontsize=8, transform=ax.get_xaxis_transform(), rotation=90, va='bottom')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
    fig.autofmt_xdate(rotation=30)
    ax.set_xlabel('時刻'); ax.set_ylabel('HR (bpm)')
    ax.set_title('HR 時系列（ノイズ除去確認）')
    ax.legend(fontsize=9); ax.grid(axis='y', linestyle=':', alpha=0.5)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.divider()

# ── ③ FLAG区間・計算設定 ───────────────────────────────────────────────────────
st.header('③ FLAG区間・計算設定')

df_work = st.session_state.df_work
if df_work is not None:
    segs = get_segments(df_work)

    if segs:
        # FLAG区間一覧
        seg_table = pd.DataFrame([{
            'FLAG': fv,
            '開始時刻': ts_to_str(t0), '終了時刻': ts_to_str(t1),
            '区間長(秒)': f'{t1-t0:.0f}', '区間長(分)': f'{(t1-t0)/60:.1f}',
            'データ点数': len(seg)
        } for fv, t0, t1, seg in segs])
        st.dataframe(seg_table, use_container_width=True, hide_index=True)

        # FLAG選択
        st.subheader('集計するFLAGを選択')
        flag_cols = st.columns(len(segs))
        flag_selected = {}
        for i, (fv, *_) in enumerate(segs):
            flag_selected[fv] = flag_cols[i].checkbox(f'FLAG {fv}', value=True)

        st.subheader('計算設定')
        mc1, mc2 = st.columns(2)
        with mc1:
            st.write('**集計範囲（複数選択可）**')
            mode_first  = st.checkbox('最初', value=True)
            mode_middle = st.checkbox('中間')
            mode_last   = st.checkbox('最後')
            mode_full   = st.checkbox('全体')
            win_sec = st.number_input('ウィンドウ幅 N (秒)', value=180, step=30, min_value=10)
        with mc2:
            st.write('**算出する統計量**')
            stat_mean = st.checkbox('平均', value=True)
            stat_sd   = st.checkbox('SD（標準偏差）', value=True)
            stat_rms  = st.checkbox('RMS  √(Σx²/n)', value=True)
            st.write('**計算対象列**')
            all_cols = [('HR', True), ('PPI', True), ('RRI', False),
                        ('HF', False), ('LF', False), ('LF/HF', False),
                        ('D-SCORE', False), ('LnHF', False)]
            col_selected = {}
            ccols = st.columns(4)
            for i, (col, default) in enumerate(all_cols):
                col_selected[col] = ccols[i % 4].checkbox(col, value=default)

        if st.button('　計算 実行　', type='primary'):
            modes = ([('first', win_sec)] if mode_first else []) + \
                    ([('middle', win_sec)] if mode_middle else []) + \
                    ([('last', win_sec)] if mode_last else []) + \
                    ([('full', win_sec)] if mode_full else [])
            target = [c for c, v in col_selected.items() if v and c in df_work.columns]
            stats  = ([('mean', '平均')] if stat_mean else []) + \
                     ([('sd',   'SD')]   if stat_sd   else []) + \
                     ([('rms',  'RMS')]  if stat_rms  else [])

            if not modes:
                st.warning('集計範囲を選択してください')
            elif not target:
                st.warning('計算対象列を選択してください')
            elif not stats:
                st.warning('統計量を選択してください')
            else:
                rows = []
                for fv, t0, t1, seg in segs:
                    if not flag_selected.get(fv, False):
                        continue
                    for mode, win in modes:
                        ws, we, label = make_window(mode, t0, t1, win)
                        wdf = seg[(seg['TIMESTAMP'] >= ws) & (seg['TIMESTAMP'] < we)]
                        if len(wdf) == 0:
                            continue
                        row = {'FLAG': fv, '集計範囲': label,
                               '開始時刻': ts_to_str(ws), '終了時刻': ts_to_str(we),
                               'データ数': len(wdf)}
                        for col in target:
                            vals = pd.to_numeric(wdf[col], errors='coerce').dropna()
                            if len(vals) > 0:
                                for key, label2 in stats:
                                    if key == 'mean':
                                        row[f'{col}_平均'] = round(float(vals.mean()), 4)
                                    elif key == 'sd':
                                        row[f'{col}_SD'] = round(float(vals.std(ddof=1)), 4)
                                    elif key == 'rms':
                                        row[f'{col}_RMS'] = round(float(np.sqrt((vals**2).mean())), 4)
                            else:
                                for key, label2 in stats:
                                    row[f'{col}_{label2}'] = np.nan
                        rows.append(row)
                st.session_state.results = pd.DataFrame(rows)
                st.success(f'計算完了: {len(rows)} 行')
    else:
        st.warning('FLAG区間が検出されません')
else:
    st.info('データを読み込んでください')

st.divider()

# ── ④ 結果 ───────────────────────────────────────────────────────────────────
st.header('④ 計算結果')

if st.session_state.results is not None:
    results = st.session_state.results
    st.dataframe(results, use_container_width=True, hide_index=True)

    # Excelダウンロード
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        results.to_excel(writer, sheet_name='解析結果', index=False)
        if st.session_state.df_work is not None:
            st.session_state.df_work.to_excel(writer, sheet_name='加工後データ', index=False)
    today = datetime.now().strftime('%Y%m%d_%H%M')
    st.download_button(
        label='Excelをダウンロード',
        data=buf.getvalue(),
        file_name=f'{today}_自律神経解析結果.xlsx',
        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
else:
    st.info('計算を実行すると結果が表示されます')
