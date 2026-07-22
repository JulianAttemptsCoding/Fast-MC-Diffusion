from __future__ import annotations
from dataclasses import dataclass,asdict
import json
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance, ks_2samp
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold,cross_val_predict

@dataclass
class MetricResult:
    reference_mean: float
    generated_mean: float
    relative_mean_bias: float
    wasserstein1: float
    ks: float
    js: float


def _js(a,b,bins=80):
    lo=min(np.min(a),np.min(b)); hi=max(np.max(a),np.max(b))
    if hi<=lo:return 0.0
    pa,_=np.histogram(a,bins=bins,range=(lo,hi),density=False); pb,_=np.histogram(b,bins=bins,range=(lo,hi),density=False)
    pa=(pa+1e-12)/np.sum(pa+1e-12); pb=(pb+1e-12)/np.sum(pb+1e-12)
    return float(jensenshannon(pa,pb,base=2)**2)

def compare_1d(ref,gen)->MetricResult:
    ref=np.asarray(ref,float); gen=np.asarray(gen,float); rm=float(ref.mean()); gm=float(gen.mean())
    return MetricResult(rm,gm,(gm-rm)/max(abs(rm),1e-12),float(wasserstein_distance(ref,gen)),float(ks_2samp(ref,gen).statistic),_js(ref,gen))

def bootstrap_ci(ref,gen,metric_fn=lambda a,b:(np.mean(b)-np.mean(a))/max(abs(np.mean(a)),1e-12),n_boot=500,seed=123,alpha=.05):
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(n_boot): vals.append(metric_fn(rng.choice(ref,len(ref),True),rng.choice(gen,len(gen),True)))
    return float(np.quantile(vals,alpha/2)),float(np.quantile(vals,1-alpha/2))

def high_level_features(ecal,hcal):
    total_e=ecal.sum(1); layer=hcal.sum(2); total_h=layer.sum(1); hit=(hcal>1e-6).sum((1,2))
    depth=(layer*np.arange(1,65)[None]).sum(1)/np.maximum(total_h,1e-12)
    return np.c_[total_e,total_h,total_e+total_h,total_e/np.maximum(total_e+total_h,1e-12),hit,depth,layer.max(1),layer[:,-8:].sum(1)]

def classifier_two_sample_auc(x_ref,x_gen,seed=123):
    x=np.vstack([x_ref,x_gen]); y=np.r_[np.zeros(len(x_ref)),np.ones(len(x_gen))]
    cv=StratifiedKFold(3,shuffle=True,random_state=seed); clf=LogisticRegression(max_iter=200,random_state=seed)
    p=cross_val_predict(clf,x,y,cv=cv,method='predict_proba')[:,1]
    auc=float(roc_auc_score(y,p)); return max(auc,1-auc)

def energy_resolution(values):
    values=np.asarray(values,float); return float(np.std(values,ddof=1)/max(np.mean(values),1e-12))

def conditional_energy_report(p4e,ref_total,gen_total,bins=(50,75,100,150,200,250)):
    out={}
    edges=np.asarray(bins,float)
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(p4e>=lo)&(p4e<hi)
        if m.sum()<100: continue
        r=compare_1d(ref_total[m],gen_total[m]); rr=energy_resolution(ref_total[m]); gr=energy_resolution(gen_total[m])
        out[f'{lo:g}-{hi:g}']={**asdict(r),'reference_resolution':rr,'generated_resolution':gr,'relative_resolution_difference':(gr-rr)/max(rr,1e-12),'n':int(m.sum())}
    return out

def acceptance_gates(report,auc,*,mean_bias=0.01,res_diff=.05,auc_max=.58):
    failures=[]
    for b,r in report.items():
        if abs(r['relative_mean_bias'])>mean_bias: failures.append(f'{b}: mean bias')
        if abs(r['relative_resolution_difference'])>res_diff: failures.append(f'{b}: resolution')
    if auc>auc_max: failures.append('classifier AUC')
    return {'passed':not failures,'failures':failures,'thresholds':{'mean_bias':mean_bias,'resolution_relative':res_diff,'auc':auc_max}}

def save_report(path,report):
    Path(path).parent.mkdir(parents=True,exist_ok=True); Path(path).write_text(json.dumps(report,indent=2))


def transverse_moments(ecal: np.ndarray, hcal: np.ndarray, ecal_xy: np.ndarray, hcal_xy: np.ndarray,
                       hcal_mask: np.ndarray) -> np.ndarray:
    """Per-event energy-weighted transverse centroid (x,y) and RMS spread, pooling
    ECAL+HCAL cells at their geometry positions. Returns [N,3]: (centroid_r, rms, n_cells_active).
    Plan.md 13.1: transverse centroid, transverse RMS."""
    n = ecal.shape[0]
    ex, ey = ecal_xy[:, 0], ecal_xy[:, 1]
    hx = np.broadcast_to(hcal_xy[..., 0], hcal.shape)
    hy = np.broadcast_to(hcal_xy[..., 1], hcal.shape)
    valid = np.broadcast_to(hcal_mask, hcal.shape)
    hcal_masked = hcal * valid
    total_e = ecal.sum(1) + hcal_masked.sum((1, 2))
    total_e_safe = np.maximum(total_e, 1e-12)
    cx = (ecal * ex[None]).sum(1) + (hcal_masked * hx).sum((1, 2))
    cy = (ecal * ey[None]).sum(1) + (hcal_masked * hy).sum((1, 2))
    cx /= total_e_safe; cy /= total_e_safe
    dx2 = (ecal * (ex[None] - cx[:, None]) ** 2).sum(1) + (hcal_masked * (hx - cx[:, None, None]) ** 2).sum((1, 2))
    dy2 = (ecal * (ey[None] - cy[:, None]) ** 2).sum(1) + (hcal_masked * (hy - cy[:, None, None]) ** 2).sum((1, 2))
    rms = np.sqrt(np.maximum(dx2 + dy2, 0) / total_e_safe)
    centroid_r = np.sqrt(cx ** 2 + cy ** 2)
    n_active = (ecal > 1e-6).sum(1) + (hcal_masked > 1e-6).sum((1, 2))
    return np.c_[centroid_r, rms, n_active].astype(np.float64) if n else np.zeros((0, 3))


def shower_start_layer(hcal: np.ndarray, hcal_mask: np.ndarray, threshold_gev: float = 1e-4) -> np.ndarray:
    """Per-event first HCAL layer index (0-63) whose total energy exceeds threshold_gev;
    64 (one past the last valid layer) if no layer exceeds it. Plan.md 13.1: shower-start layer."""
    layer_energy = (hcal * hcal_mask[None]).sum(-1)  # [N,64]
    hit = layer_energy > threshold_gev
    n, layers = hit.shape
    idx = np.where(hit.any(1), hit.argmax(1), layers)
    return idx.astype(np.int64)


def layer_correlation_matrix(ecal: np.ndarray, hcal: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix [65,65] of per-event layer energies (ECAL then 64
    HCAL layers), across the event axis. Plan.md 13.1: cross-layer energy correlations,
    event-to-event covariance matrix of layer energies."""
    layers = np.concatenate([ecal.sum(1, keepdims=True), hcal.sum(2)], axis=1)  # [N,65]
    return np.corrcoef(layers, rowvar=False)


def occupancy_per_channel(ecal: np.ndarray, hcal: np.ndarray, hcal_mask: np.ndarray, threshold: float = 1e-6) -> dict:
    """Per-channel hit probability, matching plan.md's occupancy acceptance metric
    (channel occupancy absolute error <= 0.01 where reference occupancy >= 0.05)."""
    return {
        "ecal_occupancy": (ecal > threshold).mean(0),
        "hcal_occupancy": np.where(hcal_mask, (hcal > threshold).mean(0), 0.0),
    }


def occupancy_absolute_error(ref_ecal: np.ndarray, gen_ecal: np.ndarray, ref_hcal: np.ndarray, gen_hcal: np.ndarray,
                             hcal_mask: np.ndarray, threshold: float = 1e-6, min_ref_occupancy: float = 0.05) -> dict:
    ref_occ = occupancy_per_channel(ref_ecal, ref_hcal, hcal_mask, threshold)
    gen_occ = occupancy_per_channel(gen_ecal, gen_hcal, hcal_mask, threshold)
    ecal_err = np.abs(gen_occ["ecal_occupancy"] - ref_occ["ecal_occupancy"])
    hcal_err = np.abs(gen_occ["hcal_occupancy"] - ref_occ["hcal_occupancy"])
    ecal_sel = ref_occ["ecal_occupancy"] >= min_ref_occupancy
    hcal_sel = (ref_occ["hcal_occupancy"] >= min_ref_occupancy) & hcal_mask
    return {
        "ecal_max_abs_error_above_threshold": float(ecal_err[ecal_sel].max()) if ecal_sel.any() else 0.0,
        "hcal_max_abs_error_above_threshold": float(hcal_err[hcal_sel].max()) if hcal_sel.any() else 0.0,
        "ecal_n_channels_checked": int(ecal_sel.sum()), "hcal_n_channels_checked": int(hcal_sel.sum()),
    }
