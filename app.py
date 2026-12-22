import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
st.set_page_config(page_title='Crypto Z-score', layout='wide')
st.title('BTC / ETH — Crypto Z-score')
TF={'15m':96,'1h':24,'1d':1}
@st.cache_data(ttl=60)
def candles(symbol, tf, count):
    rows=[]; end=None
    while len(rows)<count:
        params={'symbol':symbol,'interval':tf,'limit':min(1000,count-len(rows))}
        if end is not None: params['endTime']=end
        r=requests.get('https://data-api.binance.vision/api/v3/klines',params=params,timeout=20); r.raise_for_status(); batch=r.json()
        if not batch: break
        rows=batch+rows; end=batch[0][0]-1
    d=pd.DataFrame(rows,columns=['time','open','high','low','close','volume','end','q','n','a','b','ignore'])
    d=d[d.end < int(time.time()*1000)].copy()
    d.index=pd.to_datetime(d.time,unit='ms',utc=True)
    return d[['open','high','low','close','volume']].astype(float).sort_index()
def z(s,n):
    r=s.rolling(n,min_periods=n); return (s-r.mean())/r.std(ddof=0).replace(0,np.nan)
def indicators(d,tf,lookback,volwindow):
    d=d.copy(); k=TF[tf]
    d['Price Z']=z(d.close,lookback*k)
    d['Volatility']=np.log(d.close).diff().rolling(max(2,volwindow*k)).std(ddof=0)*np.sqrt(365*k)*100
    d['Volatility Z']=z(d.Volatility,lookback*k)
    for days in (1,7,14):
        for col in ('Price Z','Volatility Z'): d[f'{col} MA {days}d']=d[col].rolling(days*k).mean()
    return d
with st.sidebar:
    symbol=st.selectbox('Актив',['BTCUSDT','ETHUSDT']); tf=st.radio('График',list(TF)); lookback=st.slider('Окно Z-score, дней',7,90,30); volwindow=st.slider('Окно волатильности, дней',2,14,7); history=st.slider('История графика, дней',7,90,30); auto=st.checkbox('Автообновление каждую минуту',True)
    if st.button('Обновить сейчас'): st.cache_data.clear()
@st.fragment(run_every=60 if auto else None)
def dashboard():
    data={}
    for t,k in TF.items():
        try: data[t]=indicators(candles(symbol,t,(history+lookback+volwindow+15)*k+2),t,lookback,volwindow)
        except Exception as e: st.error(f'{t}: ошибка получения данных: {e}')
    if tf not in data: return
    d=data[tf].tail(history*TF[tf]); st.caption('Binance Spot • USDT • UTC • только закрытые свечи')
    if d.empty: st.warning('Нет данных'); return
    st.metric('Последняя цена закрытия',f'{d.close.iloc[-1]:,.2f} USDT')
    fig=go.Figure(go.Candlestick(x=d.index,open=d.open,high=d.high,low=d.low,close=d.close)); fig.update_layout(xaxis_rangeslider_visible=False,height=420); st.plotly_chart(fig,use_container_width=True)
    for col in ('Price Z','Volatility Z'):
        st.subheader(col); fig=go.Figure()
        for name in [col]+[f'{col} MA {n}d' for n in (1,7,14)]: fig.add_scatter(x=d.index,y=d[name],name=name,mode='lines')
        for level in (-2,0,2): fig.add_hline(y=level,line_dash='dot')
        fig.update_layout(height=330); st.plotly_chart(fig,use_container_width=True)
    st.subheader('Сводка по таймфреймам')
    cols=['Price Z','Volatility Z']+[f'{c} MA {n}d' for c in ('Price Z','Volatility Z') for n in (1,7,14)]
    table=pd.DataFrame({t:x.iloc[-1][cols] for t,x in data.items() if not x.empty}).T
    table.loc['Среднее TF']=table.mean(axis=0,skipna=False) if len(table)==3 else np.nan
    st.dataframe(table.round(3)); st.download_button('CSV выбранного TF',d.to_csv().encode('utf-8'),f'{symbol}_{tf}.csv','text/csv')
dashboard()
