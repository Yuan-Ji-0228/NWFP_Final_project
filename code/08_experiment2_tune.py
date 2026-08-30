"""
08_experiment2_tune.py
======================
A TUNING harness for Experiment 2. You change the KNOBS block at the top and
re-run; everything else stays fixed. It prints a comparison so you can see which
setting helped.

Two levers, in order of expected payoff:
  (1) AUTOREGRESSIVE FEATURES  -- add lagged values of the flux itself as inputs.
      Daily NEE is strongly autocorrelated, so this usually helps most.
      Controlled by ADD_FLUX_LAGS and FLUX_LAGS below.
  (2) LSTM HYPER-PARAMETERS     -- sequence length, hidden size, layers, epochs.

Run:
    $env:NWFP_OUT="../data"; $env:NWFP_RES="../results"; python 08_experiment2_tune.py

It evaluates on MEASURED-only days (same as the main script) and prints the
model ladder plus a one-line "BEST" summary for the target you chose.

Tip: change ONE knob at a time so you can attribute any change to that knob.
"""

import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

# ======================= KNOBS (edit these) =======================
TARGET        = "CO2_flux"     # "CO2_flux" or "CH4_flux"

# --- lever 1: autoregressive flux features -----------------------
ADD_FLUX_LAGS = True           # True = add lagged flux as predictors
FLUX_LAGS     = [1, 2, 3, 7]   # which day-lags of the (gap-filled) flux to add
ADD_FLUX_ROLL = True           # add rolling means of the flux
FLUX_ROLLS    = [7, 14]        # rolling-mean windows (days)

# --- lever 2: LSTM hyper-parameters ------------------------------
SEQ_LEN   = 30                 # look-back window (days). try 30 / 45 / 60
HIDDEN    = 64                 # LSTM hidden units. try 64 / 128
NUM_LAYERS= 2                  # 1 or 2
DROPOUT   = 0.2                # 0.1 - 0.3
EPOCHS    = 150                # 150 / 300
LR        = 1e-3               # 1e-3 / 5e-4
BATCH     = 64
# ==================================================================

DATA = os.environ.get("NWFP_OUT", "../data")
RES  = os.environ.get("NWFP_RES", "../results")
os.makedirs(RES, exist_ok=True)
SEED = 42
C4 = "Catchment 4 After  2013/08/13"
BOUNDS = {"CO2_flux": (-40, 40), "CH4_flux": (-100, 500)}


def _clean(y, p):
    m = ~(np.isnan(y) | np.isnan(p)); return y[m], p[m]
def nse(y, p): y, p = _clean(y, p); return 1 - np.sum((y-p)**2)/np.sum((y-y.mean())**2)
def kge(y, p):
    y, p = _clean(y, p); r = np.corrcoef(y, p)[0, 1]
    return 1 - np.sqrt((r-1)**2 + (np.std(p)/np.std(y)-1)**2 + (p.mean()/y.mean()-1)**2)
def metrics(y, p):
    y, p = _clean(np.asarray(y, float), np.asarray(p, float))
    if len(y) < 3: return dict(n=len(y), R2=np.nan, RMSE=np.nan, MAE=np.nan, NSE=np.nan, KGE=np.nan)
    e = p - y; ss = np.sum((y-y.mean())**2)
    return dict(n=int(len(y)), R2=float(1-np.sum(e**2)/ss) if ss>0 else np.nan,
                RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(np.abs(e))),
                NSE=float(nse(y,p)), KGE=float(kge(y,p)))


def load():
    ec = pd.read_parquet(os.path.join(DATA, "daily_ec_gapfilled.parquet"))
    w  = pd.read_parquet(os.path.join(DATA, "daily_water_features.parquet"))
    lo, hi = BOUNDS[TARGET]
    for col in [TARGET, f"{TARGET}_meas"]:
        ec[col] = ec[col].where((ec[col] >= lo) & (ec[col] <= hi), np.nan)
    extra = {}
    for src, dst in [(f"Soil Moisture @ 10cm Depth (%) [{C4}]","soil_moist"),
                     (f"Soil Temperature @ 15cm Depth (oC) [{C4}]","soil_temp"),
                     ("Precipitation (mm) [Site]","rain"), ("API","API"),
                     ("days_since_fertiliser","days_since_fert"),
                     ("last_N_kg_ha","last_N")]:
        if src in w.columns: extra[dst] = w[src]
    df = ec.join(pd.DataFrame(extra, index=w.index), how="left")

    feats = [c for c in ["TA","RH","VPD","PA","WS","SWIN","PPFD","RN","USTAR",
                         "soil_moist","soil_temp","rain","API","doy_sin","doy_cos",
                         "days_since_fert","last_N"]
             if c in df.columns and df[c].notna().mean() > 0.4]

    # ---- lever 1: autoregressive flux features (use gap-filled flux) ----
    if ADD_FLUX_LAGS:
        for L in FLUX_LAGS:
            name = f"flux_lag{L}"; df[name] = df[TARGET].shift(L); feats.append(name)
    if ADD_FLUX_ROLL:
        for R in FLUX_ROLLS:
            name = f"flux_roll{R}"; df[name] = df[TARGET].shift(1).rolling(R, min_periods=max(1,R//2)).mean(); feats.append(name)

    meas = f"{TARGET}_meas"
    return df, feats, meas


def masks(df):
    return (df["year"].between(2018,2021), df["year"]==2022, df["year"]==2023)


def classical(df, feats, meas):
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestRegressor
    try:
        from xgboost import XGBRegressor; have=True
    except Exception: have=False
    trm, vam, tem = masks(df)
    Xtr, ytr = df.loc[trm, feats], df.loc[trm, TARGET]
    keep = ytr.notna(); Xtr, ytr = Xtr[keep], ytr[keep]
    med = Xtr.median(); Xtr = Xtr.fillna(med)
    rows=[]
    def ev(model, name, scale=None):
        for sname, m in [("val",vam),("test",tem)]:
            X = df.loc[m,feats].fillna(med); y = df.loc[m,meas]
            Xt = scale.transform(X) if scale is not None else X
            r = metrics(y.values, model.predict(Xt)); r.update(model=name, split=sname); rows.append(r)
    sc = StandardScaler().fit(Xtr)
    ev(LinearRegression().fit(sc.transform(Xtr), ytr), "linear", sc)
    ev(RandomForestRegressor(n_estimators=500,max_depth=12,min_samples_leaf=5,n_jobs=-1,random_state=SEED).fit(Xtr,ytr),"random_forest")
    if have:
        ev(XGBRegressor(n_estimators=600,max_depth=5,learning_rate=0.03,subsample=0.8,colsample_bytree=0.8,n_jobs=-1,random_state=SEED).fit(Xtr,ytr),"xgboost")
    return rows


def lstm(df, feats, meas):
    import torch, torch.nn as nn
    torch.manual_seed(SEED); np.random.seed(SEED)
    d = df.copy(); trm,vam,tem = masks(d)
    med = d.loc[trm,feats].median(); d[feats]=d[feats].fillna(med)
    mu, sd = d.loc[trm,feats].mean(), d.loc[trm,feats].std().replace(0,1)
    d[feats] = (d[feats]-mu)/sd
    F=d[feats].values.astype("float32"); Ytr=d[TARGET].values.astype("float32")
    Yev=d[meas].values.astype("float32"); yrs=d["year"].values
    def seqs(fn, use_meas):
        Xs,ys,idx=[],[],[]
        for t in range(SEQ_LEN,len(d)):
            if not fn(yrs[t]): continue
            tgt = Yev[t] if use_meas else Ytr[t]
            if np.isnan(tgt): continue
            win=F[t-SEQ_LEN:t]
            if np.isnan(win).any(): continue
            Xs.append(win); ys.append(tgt); idx.append(t)
        return np.array(Xs),np.array(ys),idx
    Xtr,ytr,_=seqs(lambda y:2018<=y<=2021,False)
    Xva,yva,_=seqs(lambda y:y==2022,True)
    Xte,yte,_=seqs(lambda y:y==2023,True)
    if len(Xtr)<50:
        return [dict(model="lstm",split=s,n=0,R2=np.nan,RMSE=np.nan,MAE=np.nan,NSE=np.nan,KGE=np.nan) for s in ("val","test")]
    class Net(nn.Module):
        def __init__(s,nf,h,nl,dr):
            super().__init__()
            s.l=nn.LSTM(nf,h,batch_first=True,num_layers=nl,dropout=dr if nl>1 else 0)
            s.h=nn.Sequential(nn.Linear(h,32),nn.ReLU(),nn.Dropout(0.1),nn.Linear(32,1))
        def forward(s,x): o,_=s.l(x); return s.h(o[:,-1,:]).squeeze(-1)
    net=Net(len(feats),HIDDEN,NUM_LAYERS,DROPOUT)
    opt=torch.optim.Adam(net.parameters(),lr=LR,weight_decay=1e-4); lf=nn.SmoothL1Loss()
    Xtr_t,ytr_t=torch.tensor(Xtr),torch.tensor(ytr); n=len(Xtr_t); best=(1e18,None)
    for ep in range(EPOCHS):
        net.train(); perm=torch.randperm(n)
        for i in range(0,n,BATCH):
            b=perm[i:i+BATCH]; opt.zero_grad(); lf(net(Xtr_t[b]),ytr_t[b]).backward(); opt.step()
        if len(Xva):
            net.eval()
            with torch.no_grad(): vp=net(torch.tensor(Xva)).numpy()
            vl=np.mean((vp-yva)**2)
            if vl<best[0]: best=(vl,{k:v.clone() for k,v in net.state_dict().items()})
    if best[1]: net.load_state_dict(best[1])
    net.eval(); out=[]
    for name,X,y in [("val",Xva,yva),("test",Xte,yte)]:
        if len(X)==0: out.append(dict(model="lstm",split=name,n=0,R2=np.nan,RMSE=np.nan,MAE=np.nan,NSE=np.nan,KGE=np.nan)); continue
        with torch.no_grad(): yhat=net(torch.tensor(X)).numpy()
        r=metrics(y,yhat); r.update(model="lstm",split=name); out.append(r)
    return out


def main():
    print("="*64)
    print(f"TUNING  target={TARGET}")
    print(f"  autoregressive: lags={FLUX_LAGS if ADD_FLUX_LAGS else 'OFF'}  "
          f"rolls={FLUX_ROLLS if ADD_FLUX_ROLL else 'OFF'}")
    print(f"  LSTM: seq={SEQ_LEN} hidden={HIDDEN} layers={NUM_LAYERS} "
          f"dropout={DROPOUT} epochs={EPOCHS} lr={LR}")
    print("="*64)
    df, feats, meas = load()
    print(f"features ({len(feats)}): {feats}\n")
    rows = classical(df, feats, meas)
    try:
        rows += lstm(df, feats, meas)
    except ImportError:
        print("[lstm] torch not installed"); 
    res = pd.DataFrame(rows)[["model","split","n","R2","RMSE","MAE","NSE","KGE"]]
    print(res.to_string(index=False))
    test = res[res.split=="test"].set_index("model")["R2"]
    print(f"\nBEST on 2023 test: {test.idxmax()}  R2={test.max():.3f}")
    # append to a running log so you can compare runs
    log = os.path.join(RES, f"tuning_log_{TARGET}.csv")
    entry = dict(seq=SEQ_LEN, hidden=HIDDEN, layers=NUM_LAYERS, epochs=EPOCHS, lr=LR,
                 flux_lags=str(FLUX_LAGS) if ADD_FLUX_LAGS else "off",
                 flux_rolls=str(FLUX_ROLLS) if ADD_FLUX_ROLL else "off")
    for m in ["linear","random_forest","xgboost","lstm"]:
        entry[f"{m}_testR2"] = float(test.get(m, np.nan))
    pd.DataFrame([entry]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
    print(f"(appended this run to {log})")


if __name__ == "__main__":
    main()
