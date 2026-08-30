"""
15_learning_curve.py
====================
Does daily CO2 NEE prediction plateau because of INFORMATION CONTENT or because
of TRAINING DATA VOLUME?

Experiment 2 found linear regression (test R2 = 0.380) matching random forest
(0.381) and beating the LSTM (0.277), and concluded the ceiling was set by
information rather than model capacity. That conclusion was inferred from the
FAILURE of a hyper-parameter search, which is weak evidence: a tuning search can
fail for many reasons. This script tests it directly.

Design
  * Training window is expanded backwards from the end of the training period
    (2021-12-31), so each point answers "if I had only the most recent N days of
    history, how well would I do on 2023?".
  * Validation year (2022) and test year (2023) are held fixed throughout.
  * Evaluation is measured-only, as everywhere else in this study.

Reading the result
  * A curve that is still RISING at full data  -> data-limited; collect more.
  * A curve that has PLATEAUED                 -> information-limited; collect
                                                  different variables instead.

Also reported: the effect of the TRAINING TARGET. Experiment 2 trains on the
gap-filled flux series (more rows) and evaluates measured-only. This script also
trains on the measured-only series, holding everything else constant.

Outputs:
  results/exp2_learning_curve.csv
  results/exp2_train_target_comparison.csv
  figures/exp2_learning_curve.png
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from _exp2_common import load, split_masks, metrics, RES, FIG, SEED

os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 130})

TARGET = "CO2_flux"
FRACTIONS = [0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90, 1.00]
SEQ_LEN = 45
HIDDEN = 64
LAYERS = 2
EPOCHS = 150
PATIENCE = 15

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


class LSTMReg(nn.Module if HAVE_TORCH else object):
    def __init__(self, n_feat):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, HIDDEN, LAYERS, batch_first=True,
                            dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(HIDDEN, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def make_sequences(X, y, mask_eval):
    """Windows of SEQ_LEN ending on each row where mask_eval is True."""
    Xs, ys, idx = [], [], []
    Xv = X.values
    for i in range(SEQ_LEN, len(X)):
        if not mask_eval[i] or np.isnan(y[i]):
            continue
        w = Xv[i - SEQ_LEN:i]
        if np.isnan(w).any():
            continue
        Xs.append(w); ys.append(y[i]); idx.append(i)
    if not Xs:
        return None, None, None
    return np.stack(Xs), np.array(ys), np.array(idx)


def fit_lstm(Xtr, ytr, Xva, yva):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = LSTMReg(Xtr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    yva_t = torch.tensor(yva, dtype=torch.float32)
    best, best_state, bad = np.inf, None, 0
    n = len(Xtr_t)
    bs = 64
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for b in range(0, n, bs):
            j = perm[b:b + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[j]), ytr_t[j])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xva_t), yva_t).item()
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def main():
    df, feats, meas, _ = load(TARGET)
    trm, vam, tem = split_masks(df)
    tr_idx = df.index[trm]
    n_tr_days = len(tr_idx)

    rows = []
    for frac in FRACTIONS:
        k = int(round(frac * n_tr_days))
        window = tr_idx[-k:]                       # most recent k days
        sub = df.index.isin(window)

        Xtr = df.loc[sub, feats]
        ytr = df.loc[sub, TARGET]
        keep = ytr.notna()
        Xtr, ytr = Xtr[keep], ytr[keep]
        # a short window can leave a column entirely empty -> fall back to
        # the full-period median, then to zero, so the imputer is always defined
        med = Xtr.median().fillna(df[feats].median()).fillna(0.0)
        Xtr_i = Xtr.fillna(med)

        def ev(model, scaler=None):
            X = df.loc[tem, feats].fillna(med)
            y = df.loc[tem, meas]
            Xt = scaler.transform(X) if scaler is not None else X
            p = pd.Series(model.predict(Xt), index=X.index).reindex(y.index)
            return metrics(y.values, p.values)

        sc = StandardScaler().fit(Xtr_i)
        lin = LinearRegression().fit(sc.transform(Xtr_i), ytr)
        rows.append(dict(model="linear", frac=frac, n_train=len(ytr),
                         **ev(lin, sc)))

        rf = RandomForestRegressor(n_estimators=500, max_depth=12,
                                   min_samples_leaf=5, n_jobs=-1,
                                   random_state=SEED).fit(Xtr_i, ytr)
        rows.append(dict(model="random_forest", frac=frac, n_train=len(ytr),
                         **ev(rf)))

        xgb = XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.03,
                           subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                           random_state=SEED).fit(Xtr_i, ytr)
        rows.append(dict(model="xgboost", frac=frac, n_train=len(ytr),
                         **ev(xgb)))

        if HAVE_TORCH:
            Xall = df[feats].fillna(med)
            scl = StandardScaler().fit(Xtr_i)
            Xsc = pd.DataFrame(scl.transform(Xall), index=Xall.index,
                               columns=feats)
            ytr_all = df[TARGET].values
            yme_all = df[meas].values
            m_tr = df.index.isin(window)
            Str = make_sequences(Xsc, ytr_all, m_tr)
            Sva = make_sequences(Xsc, yme_all, vam.values)
            Ste = make_sequences(Xsc, yme_all, tem.values)
            if Str[0] is not None and len(Str[0]) > 60 and Ste[0] is not None:
                mdl = fit_lstm(Str[0], Str[1], Sva[0], Sva[1])
                with torch.no_grad():
                    pt = mdl(torch.tensor(Ste[0], dtype=torch.float32)).numpy()
                rows.append(dict(model="lstm", frac=frac, n_train=len(Str[1]),
                                 **metrics(Ste[1], pt)))
        print(f"frac={frac:.2f} done ({len(ytr)} training rows)")

    lc = pd.DataFrame(rows)
    lc.to_csv(os.path.join(RES, "exp2_learning_curve.csv"), index=False)
    print("\n", lc.pivot_table(index="frac", columns="model",
                               values="R2").round(3).to_string())

    # ---------------- training-target comparison --------------------------
    rows2 = []
    for train_on, tag in [(TARGET, "gap-filled (as Experiment 2)"),
                          (meas, "measured-only")]:
        Xtr = df.loc[trm, feats]
        ytr = df.loc[trm, train_on]
        keep = ytr.notna()
        Xtr, ytr = Xtr[keep], ytr[keep]
        med = Xtr.median().fillna(df[feats].median()).fillna(0.0)
        Xtr_i = Xtr.fillna(med)
        sc = StandardScaler().fit(Xtr_i)
        mods = {
            "linear": (LinearRegression().fit(sc.transform(Xtr_i), ytr), sc),
            "random_forest": (RandomForestRegressor(
                n_estimators=500, max_depth=12, min_samples_leaf=5, n_jobs=-1,
                random_state=SEED).fit(Xtr_i, ytr), None),
            "xgboost": (XGBRegressor(
                n_estimators=600, max_depth=5, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                random_state=SEED).fit(Xtr_i, ytr), None),
        }
        for mn, (mdl, scl) in mods.items():
            for split, m in [("val", vam), ("test", tem)]:
                X = df.loc[m, feats].fillna(med)
                y = df.loc[m, meas]
                Xt = scl.transform(X) if scl is not None else X
                p = pd.Series(mdl.predict(Xt), index=X.index).reindex(y.index)
                rows2.append(dict(model=mn, train_target=tag, split=split,
                                  n_train=len(ytr), **metrics(y.values, p.values)))
    tt = pd.DataFrame(rows2)
    tt.to_csv(os.path.join(RES, "exp2_train_target_comparison.csv"), index=False)
    print("\n", tt[tt.split == "test"].round(3).to_string(index=False))

    # ---------------- figure ---------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for mn, col in [("linear", "tab:orange"), ("random_forest", "tab:blue"),
                    ("xgboost", "tab:green"), ("lstm", "tab:red")]:
        d = lc[lc.model == mn].sort_values("n_train")
        if len(d):
            ax[0].plot(d["n_train"], d["R2"], marker="o", ms=4, color=col,
                       label=mn)
    ax[0].set_xlabel("training days (expanding window back from 2021-12-31)")
    ax[0].set_ylabel("test $R^2$ (2023, measured-only)")
    ax[0].set_title("Learning curves")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].legend(fontsize=7)

    piv = tt[tt.split == "test"].pivot_table(index="model",
                                             columns="train_target", values="R2")
    piv.plot(kind="bar", ax=ax[1], rot=0, width=0.72,
             color=["tab:grey", "tab:purple"])
    ax[1].set_ylabel("test $R^2$ (2023, measured-only)")
    ax[1].set_title("Effect of the training target")
    ax[1].legend(fontsize=7, title=None)
    ax[1].axhline(0, color="k", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp2_learning_curve.png"))
    plt.close(fig)
    print("\nwrote results + figure")


if __name__ == "__main__":
    main()
