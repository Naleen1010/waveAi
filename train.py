"""
WaveAI Pro — Advanced Multi-Timeframe Training v2
==================================================
Trains 5 models per timeframe + meta-learner + Platt calibration.

Models per timeframe:
  1. CNN-LSTM (dilated)     → cnn_lstm_<tf>.pt
  2. Wave Transformer       → transformer_<tf>.pt
  3. TCN                    → tcn_<tf>.pt
  4. XGBoost                → xgb_wave_<tf>.pkl + xgb_dir_<tf>.pkl
  5. LightGBM (DART)        → lgb_wave_<tf>.pkl + lgb_dir_<tf>.pkl
  6. Meta-learner           → meta_<tf>.pkl
  7. Platt scaler           → platt_<tf>.pkl

Usage:
  python train.py --all                      # All timeframes
  python train.py --group swing              # 4h + 1d
  python train.py --group scalping           # 1m + 5m
  python train.py --group day_trading        # 15m + 1h
  python train.py --group position           # 1w
  python train.py --tf 4h                    # Single timeframe
  python train.py --all --skip-data          # Use cached datasets
  python train.py --resume                   # Skip already-trained TFs
  python train.py --all --device cuda        # GPU training
"""

import argparse
import asyncio
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from config.settings import ALL_PAIRS, MODEL_CONFIG, TIMEFRAMES
from models.cnn_lstm import CNNLSTMWaveModel, CNNLSTMTrainer, N_WAVES
from models.wave_transformer import WaveTransformerModel
from models.tcn_model import TCNWaveModel, TCNPredictor
from models.xgboost_model import XGBoostWaveClassifier, XGBoostDirectionClassifier
from models.lightgbm_model import LightGBMWaveClassifier, LightGBMDirectionClassifier
from models.ensemble import AdvancedEnsemble
from utils.dataset_builder import DatasetBuilder

console = Console()

MODEL_DIR = Path("models/saved")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TF_TRAIN_CONFIG = {
    "1m":  {"candle_limit":3000,"epochs":80,"batch_size":128,"fw_bars":10,"group":"scalping"},
    "5m":  {"candle_limit":2000,"epochs":70,"batch_size":128,"fw_bars": 6,"group":"scalping"},
    "15m": {"candle_limit":1500,"epochs":60,"batch_size": 96,"fw_bars": 5,"group":"day_trading"},
    "1h":  {"candle_limit":1200,"epochs":60,"batch_size": 96,"fw_bars": 5,"group":"day_trading"},
    "4h":  {"candle_limit":1000,"epochs":50,"batch_size": 64,"fw_bars": 5,"group":"swing"},
    "1d":  {"candle_limit": 800,"epochs":40,"batch_size": 64,"fw_bars": 3,"group":"swing"},
    "1w":  {"candle_limit": 400,"epochs":30,"batch_size": 32,"fw_bars": 2,"group":"position"},
}

TF_GROUPS = {
    "scalping":    ["1m","5m"],
    "day_trading": ["15m","1h"],
    "swing":       ["4h","1d"],
    "position":    ["1w"],
    "all":         ["1m","5m","15m","1h","4h","1d","1w"],
}

DEFAULT_PAIRS = [
    "BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT",
    "ADAUSDT","DOTUSDT","AVAXUSDT","LINKUSDT","MATICUSDT",
]


# ── Data utils ──────────────────────────────────────────────────────────────

def temporal_split(dataset, test_frac=0.15, val_frac=0.10):
    n = dataset["X_seq"].shape[0]
    n_test = max(int(n*test_frac), 50)
    n_val  = max(int(n*val_frac),  30)
    n_train = n - n_test - n_val
    if n_train < 100:
        n_train=int(n*0.70); n_val=int(n*0.15); n_test=n-n_train-n_val
    def _s(a): return a[:n_train], a[n_train:n_train+n_val], a[n_train+n_val:]
    keys = ["X_seq","X_flat","y_wave","y_dir","y_conf"]
    sp   = [_s(dataset[k]) for k in keys]
    train={k:sp[i][0] for i,k in enumerate(keys)}
    val  ={k:sp[i][1] for i,k in enumerate(keys)}
    test ={k:sp[i][2] for i,k in enumerate(keys)}
    logger.info(f"  Split: train={n_train} val={n_val} test={n_test}")
    return train, val, test

def make_loader(dataset, batch_size=64, shuffle=True):
    from torch.utils.data import TensorDataset, DataLoader
    X = torch.tensor(dataset["X_seq"],  dtype=torch.float32)
    w = torch.tensor(dataset["y_wave"], dtype=torch.long)
    d = torch.tensor(dataset["y_dir"],  dtype=torch.float32).unsqueeze(1)
    c = torch.tensor(dataset["y_conf"], dtype=torch.float32).unsqueeze(1)
    return DataLoader(TensorDataset(X,w,d,c), batch_size=batch_size,
                      shuffle=shuffle, num_workers=0, drop_last=False)


# ── Tree models ──────────────────────────────────────────────────────────────

def train_xgboost(train, val, tf):
    console.print("  [cyan]XGBoost[/cyan]…")
    wc = XGBoostWaveClassifier(MODEL_CONFIG["xgboost"])
    wc.fit(train["X_flat"], train["y_wave"], val["X_flat"], val["y_wave"])
    dc = XGBoostDirectionClassifier(MODEL_CONFIG["xgboost"])
    dc.fit(train["X_flat"], train["y_dir"].astype(int), val["X_flat"], val["y_dir"].astype(int))
    wp = str(MODEL_DIR/f"xgb_wave_{tf}.pkl"); dp = str(MODEL_DIR/f"xgb_dir_{tf}.pkl")
    wc.save(wp); dc.save(dp)
    wacc = (wc.predict_proba(val["X_flat"]).argmax(1)==val["y_wave"]).mean()
    dacc = ((dc.predict_proba_long(val["X_flat"])>0.5).astype(int)==val["y_dir"].astype(int)).mean()
    console.print(f"    wave={wacc:.1%} dir={dacc:.1%}")
    return wp, dp

def train_lightgbm(train, val, tf):
    console.print("  [cyan]LightGBM[/cyan]…")
    from models.lightgbm_model import LGB_AVAILABLE as _LGB_OK
    if not _LGB_OK:
        console.print("  [dim]LightGBM skipped (not installed — pip install lightgbm)[/dim]")
        return None, None
    try:
        wc = LightGBMWaveClassifier()
        wc.fit(train["X_flat"], train["y_wave"], val["X_flat"], val["y_wave"])
        dc = LightGBMDirectionClassifier()
        dc.fit(train["X_flat"], train["y_dir"].astype(int), val["X_flat"], val["y_dir"].astype(int))
        wp = str(MODEL_DIR/f"lgb_wave_{tf}.pkl"); dp = str(MODEL_DIR/f"lgb_dir_{tf}.pkl")
        wc.save(wp); dc.save(dp)
        wacc = (wc.predict_proba(val["X_flat"]).argmax(1)==val["y_wave"]).mean()
        dacc = ((dc.predict_proba_long(val["X_flat"])>0.5).astype(int)==val["y_dir"].astype(int)).mean()
        console.print(f"    wave={wacc:.1%} dir={dacc:.1%}")
        return wp, dp
    except Exception as e:
        console.print(f"    [yellow]LightGBM error: {e}[/yellow]")
        return None, None


# ── Deep models ──────────────────────────────────────────────────────────────

def _train_deep(model, criterion, optimizer, scheduler,
                train_dl, val_dl, save_path, epochs, patience, device, n_features, config):
    best_acc = 0.0; no_imp = 0; log_e = max(epochs//5, 1)
    for ep in range(1, epochs+1):
        model.train(); total_loss = 0.0
        for batch in train_dl:
            x, w, d, c = [b.to(device) for b in batch]
            optimizer.zero_grad()
            out  = model(x)
            loss = criterion(out, w, d, c)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); total_loss += loss.item()
        if scheduler: scheduler.step()
        model.eval(); cor = tot = 0
        with torch.no_grad():
            for batch in val_dl:
                x,_,d,_ = [b.to(device) for b in batch]
                out  = model(x)
                pred = (out["direction"]>0.5).float().squeeze(-1)
                if pred.dim()==0: pred=pred.unsqueeze(0)
                cor += (pred==d.squeeze(-1)).sum().item(); tot+=d.size(0)
        acc = cor/max(tot,1)
        if acc > best_acc:
            best_acc = acc; no_imp = 0
            ckpt = {"state_dict":model.state_dict(),"n_features":n_features,"config":config}
            torch.save(ckpt, save_path)
        else:
            no_imp += 1
        if ep%log_e==0:
            console.print(f"    ep {ep:3d}/{epochs} loss={total_loss/max(len(train_dl),1):.4f} dir={acc:.1%} best={best_acc:.1%}")
        if no_imp >= patience:
            console.print(f"    Early stop ep {ep}"); break
    console.print(f"    [green]Best dir={best_acc:.1%}[/green]")
    return save_path

def train_cnn_lstm(train, val, tf, epochs, batch, device, n_feat):
    console.print(f"  [cyan]CNN-LSTM[/cyan] (feats={n_feat})…")
    from models.cnn_lstm import WaveModelLoss
    cfg = MODEL_CONFIG["cnn_lstm"]
    model = CNNLSTMWaveModel(n_features=n_feat,seq_len=60,
        cnn_filters=cfg["cnn_filters"],lstm_units=cfg["lstm_units"],dropout=cfg["dropout"])
    trainer = CNNLSTMTrainer(model, lr=cfg["learning_rate"], device=device)
    sp = str(MODEL_DIR/f"cnn_lstm_{tf}.pt")
    best=0.0; no_imp=0; log_e=max(epochs//5,1)
    tl=make_loader(train,batch,True); vl=make_loader(val,batch,False)
    for ep in range(1,epochs+1):
        loss=trainer.train_epoch(tl); m=trainer.evaluate(vl)
        if m["dir_accuracy"]>best: best=m["dir_accuracy"]; trainer.save(sp); no_imp=0
        else: no_imp+=1
        if ep%log_e==0:
            console.print(f"    ep {ep:3d}/{epochs} loss={loss:.4f} wave={m['wave_accuracy']:.1%} dir={m['dir_accuracy']:.1%} best={best:.1%}")
        if no_imp>=20: console.print(f"    Early stop ep {ep}"); break
    console.print(f"    [green]Best dir={best:.1%}[/green]")
    return sp

def train_transformer(train, val, tf, epochs, batch, device, n_feat):
    console.print(f"  [cyan]Transformer[/cyan] (feats={n_feat})…")
    from models.cnn_lstm import WaveModelLoss
    cfg = MODEL_CONFIG["wave_transformer"]
    model = WaveTransformerModel(n_features=n_feat,d_model=cfg["d_model"],
        nhead=cfg["nhead"],num_layers=cfg["num_layers"],dropout=cfg["dropout"]).to(device)
    crit = WaveModelLoss()
    opt  = torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=1e-4)
    sch  = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-6)
    sp   = str(MODEL_DIR/f"transformer_{tf}.pt")
    cfg2 = {"d_model":cfg["d_model"],"nhead":cfg["nhead"],"num_layers":cfg["num_layers"],"dropout":cfg["dropout"]}
    return _train_deep(model,crit,opt,sch,
        make_loader(train,batch,True),make_loader(val,batch,False),
        sp,epochs,20,device,n_feat,cfg2)

def train_tcn(train, val, tf, epochs, batch, device, n_feat):
    console.print(f"  [cyan]TCN[/cyan] (feats={n_feat})…")
    from models.cnn_lstm import WaveModelLoss
    model = TCNWaveModel(n_features=n_feat,n_channels=64,n_levels=6,kernel_size=3,dropout=0.2).to(device)
    crit  = WaveModelLoss()
    opt   = torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=1e-4)
    sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-6)
    sp    = str(MODEL_DIR/f"tcn_{tf}.pt")
    cfg   = {"n_channels":64,"n_levels":6,"kernel_size":3,"dropout":0.2}
    return _train_deep(model,crit,opt,sch,
        make_loader(train,batch,True),make_loader(val,batch,False),
        sp,epochs,20,device,n_feat,cfg)


# ── Ensemble evaluation ──────────────────────────────────────────────────────

def evaluate_and_fit_ensemble(val, test, paths, device, tf):
    console.print(f"  [yellow]Fitting meta-learner + Platt on val ({len(val['X_seq'])} samples)…[/yellow]")
    ens = AdvancedEnsemble(
        cnn_lstm_path    = paths.get("cnn"),
        transformer_path = paths.get("tf"),
        tcn_path         = paths.get("tcn"),
        xgb_wave_path    = paths.get("xgb_w"),
        xgb_dir_path     = paths.get("xgb_d"),
        lgb_wave_path    = paths.get("lgb_w"),
        lgb_dir_path     = paths.get("lgb_d"),
        device           = device,
    )
    meta_path  = str(MODEL_DIR/f"meta_{tf}.pkl")
    platt_path = str(MODEL_DIR/f"platt_{tf}.pkl")
    val_acc = ens.fit_meta(
        val["X_seq"], val["X_flat"], val["y_dir"],
        meta_save_path=meta_path, platt_save_path=platt_path,
    )
    # Eval on test
    n=len(test["X_seq"]); cor=hc_cor=hc_tot=0
    for i in range(n):
        pred = ens.predict(test["X_seq"][i], test["X_flat"][i:i+1], float(test["y_conf"][i]))
        pd_  = 1 if pred["direction"]=="LONG" else 0
        td   = int(test["y_dir"][i])
        if pd_==td: cor+=1
        if pred["confidence"]>=70:
            hc_tot+=1
            if pd_==td: hc_cor+=1
    oa  = cor/max(n,1); hca = hc_cor/max(hc_tot,1)
    co  = "green" if oa>=0.65 else "yellow"
    ch  = "green" if hca>=0.70 else "yellow"
    console.print(f"    Test: overall=[{co}]{oa:.1%}[/{co}]  high-conf(≥70%)=[{ch}]{hca:.1%}[/{ch}]  ({hc_tot} signals)")
    return oa, hca


# ── Single TF pipeline ───────────────────────────────────────────────────────

async def train_one(tf, pairs, epochs, device, skip_data, builder):
    cfg = TF_TRAIN_CONFIG[tf]
    tf_ep = epochs or cfg["epochs"]
    console.print(Panel(
        f"[bold]TF: [cyan]{tf}[/cyan][/bold]  group={cfg['group']}  "
        f"candles={cfg['candle_limit']}  epochs={tf_ep}  batch={cfg['batch_size']}",
        expand=False))
    t0 = time.time()

    if skip_data:
        dataset = builder.load(tf)
        if dataset is None:
            console.print(f"  [red]No cached dataset for {tf}[/red]")
            return {"timeframe":tf,"status":"no_data"}
    else:
        console.print(f"  Fetching {len(pairs)} pairs × {cfg['candle_limit']} candles…")
        _patch_fw(cfg["fw_bars"])
        datasets = await builder.build_dataset(pairs, [tf], limit=cfg["candle_limit"])
        dataset  = datasets.get(tf)
        if dataset is None or dataset["X_seq"].shape[0] < 100:
            console.print(f"  [red]Insufficient data for {tf}[/red]")
            return {"timeframe":tf,"status":"insufficient_data"}

    n  = dataset["X_seq"].shape[0]; nf = dataset["X_seq"].shape[2]
    console.print(f"  Dataset: {n} samples | seq={dataset['X_seq'].shape[1:]} | flat={dataset['X_flat'].shape[1]}")
    train, val, test = temporal_split(dataset)

    xgb_w, xgb_d = train_xgboost(train, val, tf)
    lgb_w, lgb_d = train_lightgbm(train, val, tf)
    cnn_p = train_cnn_lstm(train,    val, tf, tf_ep, cfg["batch_size"], device, nf)
    tf_p  = train_transformer(train, val, tf, tf_ep, cfg["batch_size"], device, nf)
    tcn_p = train_tcn(train,         val, tf, tf_ep, cfg["batch_size"], device, nf)

    oa, hca = evaluate_and_fit_ensemble(val, test, {
        "cnn":cnn_p,"tf":tf_p,"tcn":tcn_p,
        "xgb_w":xgb_w,"xgb_d":xgb_d,"lgb_w":lgb_w,"lgb_d":lgb_d,
    }, device, tf)

    elapsed = time.time()-t0
    console.print(f"  [bold green]✅ {tf} done in {elapsed/60:.1f} min[/bold green]\n")
    return {"timeframe":tf,"status":"ok","samples":n,"overall_acc":oa,"hc_acc":hca,"elapsed_min":round(elapsed/60,1)}


def _patch_fw(fw_bars):
    import utils.dataset_builder as dsb, pandas as pd
    from utils.dataset_builder import SEQ_LEN, WAVE_TO_IDX, N_WAVES
    dsb._FW_BARS = fw_bars
    _orig = dsb.DatasetBuilder.build_dataset
    async def _pb(self, pairs, timeframes, limit=1000, fw_bars=None):
        return await _orig(self, pairs, timeframes, limit)
    dsb.DatasetBuilder.build_dataset = _pb

    def _pl(self, df, step=1):
        fw = getattr(dsb, "_FW_BARS", 5); n=len(df); rows=[]
        for end in range(SEQ_LEN, n, step):
            wc = self.engine.analyze(df.iloc[:end])
            ws = wc.current_wave
            wi = WAVE_TO_IDX.get(f"W{ws}" if not ws.startswith("W") else ws, N_WAVES-1)
            fe = min(end+fw, len(df)-1)
            fr = (df["close"].iloc[fe]-df["close"].iloc[end-1]) / df["close"].iloc[end-1]
            direction = (1 if fr>0 else 0) if abs(fr)>=0.002 else (1 if wc.signal=="LONG" else 0)
            rows.append({"bar_idx":end-1,"wave_class":wi,"direction":direction,
                         "confidence":wc.confidence,"wave_phase":int(wc.phase)})
        return pd.DataFrame(rows).set_index("bar_idx")
    dsb.WaveLabeler.label_series = _pl


def print_summary(results):
    tbl = Table(title="Training Summary", box=box.ROUNDED, header_style="bold cyan")
    tbl.add_column("TF",      style="bold", width=6)
    tbl.add_column("Group",   style="dim",  width=12)
    tbl.add_column("Samples", justify="right", width=9)
    tbl.add_column("Overall", justify="right", width=9)
    tbl.add_column("HC≥70%",  justify="right", width=9)
    tbl.add_column("Min",     justify="right", width=7)
    tbl.add_column("Status",  width=12)
    total = 0.0
    for r in results:
        if r["status"]!="ok":
            tbl.add_row(r["timeframe"],"—","—","—","—","—",f"[red]{r['status']}[/red]")
            continue
        total+=r["elapsed_min"]
        oc="green" if r["overall_acc"]>=0.65 else "yellow"
        hc="green" if r["hc_acc"]>=0.70 else "yellow"
        tbl.add_row(r["timeframe"],TF_TRAIN_CONFIG[r["timeframe"]]["group"],
            str(r["samples"]),
            f"[{oc}]{r['overall_acc']:.1%}[/{oc}]",
            f"[{hc}]{r['hc_acc']:.1%}[/{hc}]",
            f"{r['elapsed_min']:.1f}","[green]✅[/green]")
    tbl.add_section(); tbl.add_row("TOTAL","","","","",f"{total:.1f}","")
    console.print(tbl)
    console.print("\nSaved: [bold]models/saved/[/bold]  (7 files per timeframe)\n")


async def main():
    p = argparse.ArgumentParser(description="WaveAI Pro v2 Training",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog="""
Groups: scalping(1m,5m) day_trading(15m,1h) swing(4h,1d) position(1w)
Examples:
  python train.py --all
  python train.py --group swing --device cuda
  python train.py --tf 4h --skip-data
  python train.py --resume
""")
    tg = p.add_mutually_exclusive_group()
    tg.add_argument("--all",   action="store_true")
    tg.add_argument("--group", choices=list(TF_GROUPS.keys()))
    tg.add_argument("--tf",    choices=list(TF_TRAIN_CONFIG.keys()))
    p.add_argument("--device",    default="cpu", choices=["cpu","cuda","mps"])
    p.add_argument("--pairs",     nargs="+", default=DEFAULT_PAIRS)
    p.add_argument("--epochs",    type=int,  default=None)
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--resume",    action="store_true")
    args = p.parse_args()

    tfs = TF_GROUPS["all"] if args.all else \
          TF_GROUPS[args.group] if args.group else \
          [args.tf] if args.tf else TF_GROUPS["all"]

    if args.resume:
        def _done(tf):
            return all((MODEL_DIR/f"{m}_{tf}{e}").exists()
                for m,e in [("cnn_lstm",".pt"),("transformer",".pt"),("tcn",".pt"),
                             ("xgb_wave",".pkl"),("lgb_wave",".pkl")])
        skip=[t for t in tfs if _done(t)]
        if skip: console.print(f"[dim]Skipping: {', '.join(skip)}[/dim]")
        tfs=[t for t in tfs if not _done(t)]
        if not tfs: console.print("[green]All done.[/green]"); return

    # ── Auto-detect device ───────────────────────────────────────────────
    requested_device = args.device
    if args.device == "cuda":
        if not torch.cuda.is_available():
            console.print("[yellow]WARNING: CUDA requested but torch is not compiled with CUDA support.[/yellow]")
            console.print("[yellow]         Falling back to CPU. Install CUDA-enabled PyTorch:[/yellow]")
            console.print("[dim]         pip install torch --index-url https://download.pytorch.org/whl/cu121[/dim]")
            args.device = "cpu"
    elif args.device == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            console.print("[yellow]WARNING: MPS not available. Falling back to CPU.[/yellow]")
            args.device = "cpu"

    device_display = args.device
    if requested_device != args.device:
        device_display = f"{args.device} [dim](requested: {requested_device})[/dim]"

    console.print(Panel(
        f"[bold cyan]WaveAI Pro v2 — Multi-Timeframe Training[/bold cyan]\n\n"
        f"  Timeframes : [yellow]{' '.join(tfs)}[/yellow]\n"
        f"  Models     : CNN-LSTM + Transformer + TCN + XGBoost + LightGBM + Meta + Platt\n"
        f"  Pairs      : {len(args.pairs)}\n"
        f"  Device     : {device_display}\n"
        f"  Epochs     : {'adaptive' if not args.epochs else args.epochs}",
        title="Config", expand=False))

    builder = DatasetBuilder(); results = []; t0 = time.time()
    for i,tf in enumerate(tfs,1):
        console.print(f"\n[bold]━━━ [{i}/{len(tfs)}] {tf} ━━━[/bold]")
        results.append(await train_one(tf,args.pairs,args.epochs,args.device,args.skip_data,builder))

    console.print(f"\n[bold green]Done in {(time.time()-t0)/60:.1f} min[/bold green]\n")
    print_summary(results)

if __name__ == "__main__":
    asyncio.run(main())