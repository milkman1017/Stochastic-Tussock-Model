#!/usr/bin/env python3
"""Compare fitted Eriophorum mechanisms; never change the optimizer or simulator."""
# EMPIRICAL DATA
# Curasi, S. R., Fetcher, N., Wright, K. S., Weldon, D. P., & Rocha, A. V.
# (2023). Insights into the tussock growth form with model-data fusion.
# New Phytologist 239: 562-575. https://doi.org/10.1111/nph.18751
# Associated data/code archive: https://doi.org/10.5281/zenodo.6896732
#   all_data.xlsx / pluck -> harvest diameter and living-tiller counts;
#   eriophorum_tiller_count_diameter.csv -> expected local derivative.
#   figS3.xlsx / Tussock Packing -> Fig. S3 living/dead counts and diameter;
#   eriophorum_tiller_packing.csv -> expected local derivative.


# Related survey (not directly loaded by this script):
# Fetcher, N. & Shaver, G. R. (1982). Growth and tillering patterns within
# tussocks of Eriophorum vaginatum. Ecography 5: 180-186.
# https://doi.org/10.1111/j.1600-0587.1982.tb01034.x
# fetcher1982surveys.xlsx and curasi2016surveys.xlsx are in the Curasi archive;

from __future__ import annotations
import argparse
import configparser
import logging
import re
import struct
import zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
from matplotlib.colors import PowerNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from scipy.stats import wasserstein_distance
from scipy.spatial import cKDTree

LOG = logging.getLogger('tussock_analysis')
KEY = ['question', 'ecotype', 'batch', 'set_id', 'set_key']
FATES = ['alive', 'extinct', 'overflow', 'incomplete']
COLORS = ['#2e7d55', '#bd5448', '#d99737', '#9ca3af']
TRAJ = {'diameter':'Connected diameter (cm)', 'diameter_all':'Total diameter (cm)',
        'n_alive_all':'Living tillers (all)', 'n_mechanical_all':'Mechanical tillers (all)',
        'n_connected_components':'Connected components', 'largest_component_fraction':'Largest component fraction',
        'n_alive':'Living tillers (main component)',
        'dead_mechanical':'Mechanical dead tillers', 'n_retired':'Retired records',
        'living_density':'Living tillers / cm²', 'dead_density':'Mechanical dead / cm²',
        'living_fraction':'Living fraction of footprints', 'births':'Annual births',
        'deaths':'Annual deaths', 'per_capita_births':'Births / previous living tiller',
        'per_capita_deaths':'Deaths / previous living tiller',
        'mean_reproduction_probability':'Mean reproduction probability',
        'diameter_growth_10yr':'10-year radial growth (cm/year)',
        'mean_local_leaf_area_density':'Mean local living leaf area (cm2/cm2)',
        'mean_local_root_necromass_density':'Mean local root necromass (g/cm2)',
        'annual_root_input_g':'Annual root input (g)', 'total_root_necro_mass':'Remaining root necromass (g)',
        'total_root_necro_mass_cum':'Cumulative root inputs (g)',
        'total_live_leaf_mass_g':'Living leaf mass (g)', 'total_live_root_mass_g':'Living root mass (g)',
        'mean_live_root_mass_per_tiller_g':'Living root mass / tiller (g)'}
PACK = {'core_coverage':'Core covered fraction', 'core_void':'Core void fraction',
        'core_multiple':'Core multiply covered fraction', 'contact_overlap_mean':'Mean relative contact overlap',
        'excess_mm2_per_tiller':'Squared excess overlap (mm²/footprint)',
        'nearest_sep_ratio':'Median nearest separation / sum radii',
        'living_radial_mean':'Mean living radius / tussock radius',
        'dead_radial_mean':'Mean dead radius / tussock radius'}

def args_parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--h-dir',required=True,type=Path); p.add_argument('--out-dir',type=Path)
    p.add_argument('--ecotype',default=''); p.add_argument('--title'); p.add_argument('--plot-dpi',type=int,default=180)
    p.add_argument('--workers',type=int,default=4); p.add_argument('--progress-every',type=int,default=25)
    p.add_argument('--log-level',default='INFO'); p.add_argument('--log-file',type=Path)
    p.add_argument('--years',type=int,default=200,help='Fallback horizon if config_snapshot.ini missing.')
    p.add_argument('--top-n',type=int,default=8,help='Detailed plots for top N mechanisms; 0 = all. Tables always include all.')
    p.add_argument('--questions',nargs='+',help='Explicit mechanisms for detailed plots instead of top N.')
    p.add_argument('--input-data',type=Path,default=Path('input_data'))
    p.add_argument('--harvest',type=Path,help='Harvest CSV (d,N_alive) or all_data.xlsx.')
    p.add_argument('--packing-reference',type=Path,help='Packing CSV (d,N_alive,N_dead) or figS3.xlsx.')
    p.add_argument('--packing-years',nargs='+',type=int,default=[10,25,50,100,200])
    p.add_argument('--packing-sims-per-set',type=int,default=1,help='Random reproducible survivor sample per physical set; 0 disables coordinate analysis.')
    p.add_argument('--packing-failed-sims-per-set',type=int,default=1,help='Also sample failed runs for separate diagnostic packing tables.')
    p.add_argument('--packing-seed',type=int,default=123); p.add_argument('--grid-size',type=int,default=200)
    p.add_argument('--core-fraction',type=float,default=.7,help='Central disk radius / robust tussock radius.')
    p.add_argument('--skip-packing',action='store_true'); p.add_argument('--skip-plots',action='store_true')
    p.add_argument('--skip-large-compiled-csvs',action='store_true')
    p.add_argument('--include-nonstandard-files',action='store_true',help='Retained compatibility flag; one physical set loaded once.')
    p.add_argument('--min-alive',type=float); p.add_argument('--max-extinct',type=float); p.add_argument('--max-overflow',type=float)
    p.add_argument('--weight-diameter',type=float,default=1); p.add_argument('--weight-extinct',type=float,default=1)
    p.add_argument('--weight-overflow',type=float,default=1); p.add_argument('--missing-diameter-penalty',type=float,default=5); p.add_argument('--q90-weight',type=float,default=.5)
    p.add_argument('--disable-plausibility-score',action='store_true',help='Compatibility flag: old heuristic score is always removed.')
    return p.parse_args()

def num(x): return pd.to_numeric(x,errors='coerce')
def col(df,k): return num(df[k]) if k in df else pd.Series(np.nan,index=df.index,dtype=float)
def div(a,b): return a/b.where(b>0)
def finite(x):
    a=np.asarray(x,dtype=float); return a[np.isfinite(a)]
def median(x):
    a=finite(x); return float(np.median(a)) if len(a) else np.nan

def read(path):
    try: return pd.read_csv(path)
    except (OSError,ValueError,pd.errors.ParserError) as e:
        LOG.warning('Cannot read %s: %s',path,e); return pd.DataFrame()

def discover(a):
    for q in sorted(a.h_dir.iterdir()):
        if not q.is_dir(): continue
        for b in sorted(q.iterdir()):
            if not b.is_dir() or not re.fullmatch(r'resampled_fits(?:_\d+)?',b.name): continue
            for e in sorted(b.iterdir()):
                if not e.is_dir() or (a.ecotype and e.name!=a.ecotype): continue
                for s in sorted(e.iterdir()):
                    if s.is_dir() and re.fullmatch(r'set_\d+',s.name):
                        yield s,dict(zip(KEY,[q.name,e.name,b.name,s.name,'|'.join([q.name,e.name,b.name,s.name])]))

def load_set(job,a):
    s,meta=job; cfg=configparser.ConfigParser(); cfg.read(s/'config_snapshot.ini')
    horizon=cfg.getint('Tussock Model','nyears',fallback=a.years)
    expected=cfg.getint('Tussock Model','nsims',fallback=0)
    # final_population_results is written only after the final simulations.
    completed=(s/'final_population_results.csv').is_file()
    fs=[]; ys=[]; issues=[]
    for path in sorted((s/'final_sims/summaries').glob('summary_*.csv')):
        f=read(path)
        if f.empty: continue
        f=f.tail(1).copy(); f['sim_id']=int(path.stem.split('_')[-1]); fs.append(f)
    if not completed: issues.append('no final_population_results completion marker')
    f=pd.concat(fs,ignore_index=True) if fs else pd.DataFrame(columns=['sim_id'])
    if expected and len(f)!=expected: issues.append(f'{len(f)}/{expected} terminal summaries')
    # Missing/partial set is visible in inventory; do not compare partial fit as a completed set.
    usable=completed and len(f)>0 and (not expected or len(f)==expected)
    if not usable: issues.append('excluded from rankings and trajectories')
    history=read(s/'optimization_results.csv') if (s/'optimization_results.csv').is_file() else pd.DataFrame()
    if not history.empty and 'loss' in history and 'iteration' in history:
        history=history.sort_values('iteration').copy(); history['best_loss']=num(history['loss']).cummin()
        for k,v in meta.items(): history[k]=v
    else: history=pd.DataFrame()
    if usable:
        required={'final_diameter_all','alive_final_connected','n_mechanical_connected','n_connected_components','largest_component_fraction'}
        if not required.issubset(f.columns): raise ValueError(f'Legacy diameter results in {s}; use a separate sweep.')
        n=col(f,'alive_final'); t=col(f,'final_t'); over=col(f,'overflow_t').ge(0); ext=(col(f,'extinct_t').ge(0)|n.eq(0)) & ~over
        f['fate']=np.select([over,ext,n.gt(0)&t.ge(horizon)],['overflow','extinct','alive'],default='incomplete')
        f['diameter']=col(f,'final_diameter'); f['diameter_all']=col(f,'final_diameter_all'); f['n_alive_connected']=col(f,'alive_final_connected'); f['n_alive']=n; f['n_mechanical']=col(f,'n_mechanical'); f['n_retired']=col(f,'n_retired')
        f=derive(f)
        for path in sorted((s/'final_sims/yearly_summaries').glob('yearly_summary_*.csv')):
            sid=int(path.stem.split('_')[-1]); y=read(path)
            if y.empty or 'time_step' not in y: continue
            y['sim_id']=sid; y['time_step']=num(y['time_step']); y=y.dropna(subset=['time_step']).sort_values('time_step').drop_duplicates('time_step',keep='last')
            y=derive(y)
            y['births']=col(y,'births').fillna(col(y,'established_daughters'))
            cd=col(y,'cumulative_deaths'); y['deaths']=col(y,'deaths_this_step').fillna(cd.diff())
            # First annual row is a real demographic step, not a pre-event baseline.
            if len(y) and y['time_step'].iloc[0]==0 and pd.isna(y['deaths'].iloc[0]): y.loc[y.index[0],'deaths']=cd.iloc[0]
            prev=col(y,'n_alive_all').shift(); dt=y.time_step.diff()
            y['per_capita_births']=div(y.births,prev).where(dt.eq(1)); y['per_capita_deaths']=div(y.deaths,prev).where(dt.eq(1))
            lookup=y.set_index('time_step').diameter
            y['diameter_growth_10yr']=(y.diameter-y.time_step.sub(10).map(lookup))/20
            ys.append(y)
        y=pd.concat(ys,ignore_index=True) if ys else pd.DataFrame()
        if not y.empty: y=y.merge(f[['sim_id','fate']],on='sim_id',how='inner',validate='many_to_one')
        for frame in (f,y):
            for k,v in meta.items(): frame[k]=v
            frame['set_dir']=str(s); frame['horizon']=horizon
    else: f=pd.DataFrame(); y=pd.DataFrame()
    # Training diameter provenance is local to the fit; see the header and config_snapshot.ini.
    training=read(s/'sampled_training_data.csv') if (s/'sampled_training_data.csv').is_file() else pd.DataFrame()
    if meta['ecotype']!='ALL' and 'site' in training: training=training[training.site.astype(str)==meta['ecotype']]
    obs=finite(col(training,'diam')); obs=obs[obs>0]
    return f,y,history,dict(meta,set_dir=str(s),horizon=horizon,expected_sims=expected,usable=usable,issues='; '.join(issues)),obs

def derive(f):
    f=f.copy(); d=col(f,'diameter'); n=col(f,'n_alive'); m=col(f,'n_mechanical'); retired=col(f,'n_retired')
    # Never interpret n_dead as current mechanics unless independently known.
    m=m.fillna((col(f,'n_total')-retired).where(retired.notna()))
    f['n_alive_all']=n; f['n_mechanical_all']=m
    if 'n_alive_connected' in f and 'n_mechanical_connected' in f:
        n=col(f,'n_alive_connected'); m=col(f,'n_mechanical_connected')
    f['diameter']=d; f['n_alive']=n; f['n_mechanical']=m; f['n_retired']=retired
    f['dead_mechanical']=(m-n).where(m>=n); f['area_cm2']=np.pi*(d/2)**2
    f['living_density']=div(n,f.area_cm2); f['dead_density']=div(f.dead_mechanical,f.area_cm2)
    f['living_fraction']=div(n,m).where(m>=n); return f

def concat(frames):
    nonempty=[f for f in frames if not f.empty]; return pd.concat(nonempty,ignore_index=True) if nonempty else pd.DataFrame()

def stats_by(df,keys,metrics):
    if df.empty:return pd.DataFrame()
    metrics=[m for m in metrics if m in df and col(df,m).notna().any()]
    if not metrics:return df.groupby(keys,dropna=False).size().rename('n').reset_index()
    g=df.groupby(keys,dropna=False)[metrics]; out=g.median().add_suffix('_median')
    for q,tag in [(0.1,'q10'),(.9,'q90')]:out=out.join(g.quantile(q).add_suffix('_'+tag))
    out=out.join(g.count().add_suffix('_n')); return out.reset_index()

def set_metrics(f,y,h,inventory,obs_by,a):
    rows=[]
    for sk,g in f.groupby('set_key'):
        r={k:g[k].iloc[0] for k in KEY}; n=len(g); surv=g[g.fate=='alive']; r['n_sims']=n
        for fate in FATES:r['prop_'+fate]=(g.fate==fate).mean()
        r['n_survivors']=len(surv); obs=obs_by[sk]; sim=finite(surv.diameter); sim=sim[sim>0]
        w=wasserstein_distance(obs,sim) if len(obs) and len(sim) else np.nan
        scale=np.std(obs,ddof=1) if len(obs)>1 else np.nan
        r['diameter_w1_cm']=w; r['diameter_w1_normalized']=w/scale if scale>0 else np.nan
        r['n_training_diameters']=len(obs)
        for m in ['diameter','diameter_all','n_alive_all','n_mechanical_all','n_connected_components','largest_component_fraction','n_alive','dead_mechanical','living_density','dead_density','living_fraction','mean_birth_radial_percentile','mean_death_radial_percentile','total_dead_leaf_mass','total_root_necro_mass','total_live_leaf_mass_g','total_live_root_mass_g','mean_live_root_mass_per_tiller_g']:
            r[m+'_median']=median(col(surv,m))
        hg=h[h.set_key==sk] if not h.empty else pd.DataFrame()
        r['best_training_loss']=num(hg.loss).min() if 'loss' in hg else np.nan
        # Separate independent final stochastic runs and training objective (same training observations). No maturity/packing score.
        r['diameter_fit_available']=np.isfinite(r['diameter_w1_normalized'])
        # An all-failed set must not silently vanish from the score distribution.
        fit=r['diameter_w1_normalized'] if r['diameter_fit_available'] else a.missing_diameter_penalty
        r['comparison_score']=a.weight_diameter*fit+a.weight_extinct*r['prop_extinct']+a.weight_overflow*r['prop_overflow']+r['prop_incomplete'] if len(obs)>1 else np.nan
        r['passes_gate']=all([a.min_alive is None or r['prop_alive']>=a.min_alive,a.max_extinct is None or r['prop_extinct']<=a.max_extinct,a.max_overflow is None or r['prop_overflow']<=a.max_overflow])
        # Per-replicate age-window growth, only completed surviving trajectories.
        yy=y[(y.set_key==sk)&(y.fate=='alive')] if not y.empty else pd.DataFrame()
        for lo,hi in [(0,25),(25,50),(50,100),(100,200)]:
            vals=[]
            if not yy.empty:
                for _,z in yy.groupby('sim_id'):
                    z=z[z.time_step.between(lo,hi)].dropna(subset=['diameter']);
                    if len(z)>1 and z.time_step.min()==lo and z.time_step.max()==hi:vals.append(np.polyfit(z.time_step,z.diameter/2,1)[0])
            r[f'radial_growth_{lo}_{hi}_cm_yr']=median(vals)
        for age in [25,50,100,200]:
            r[f'diameter_at_{age}_cm']=median(yy.loc[yy.time_step.eq(age),'diameter']) if not yy.empty else np.nan
        ratio=[]
        if not yy.empty:
            for _,z in yy.groupby('sim_id'):
                d=z.set_index('time_step').diameter
                if 50 in d and 200 in d and d.loc[200]>0:ratio.append(d.loc[50]/d.loc[200])
        r['diameter_50_over_200_median']=median(ratio)
        rows.append(r)
    return pd.DataFrame(rows)

def load_set_with_metrics(job,a):
    # Calculate the unchanged metrics on this set's local frames in the worker.
    # Avoid repeatedly scanning the full compiled yearly and optimizer tables.
    f,y,h,inventory,obs=load_set(job,a)
    metrics=set_metrics(f,y,h,pd.DataFrame([inventory]),{inventory['set_key']:obs},a) if not f.empty else pd.DataFrame()
    return f,y,h,inventory,obs,metrics

def packing_snapshot(g,diam,core_fraction,grid_size):
    # Measure packing within the same component used for diameter; retain
    # all positive footprints in the plot so satellites remain visible.
    all_g=g
    if 'InMainComponent' in g: g=g[col(g,'InMainComponent').eq(1)]
    x=col(g,'X').to_numpy(); y=col(g,'Y').to_numpy(); r=col(g,'EffectiveFootprintRadius').fillna(col(g,'Radius')).to_numpy(); live=col(g,'Status').to_numpy()==1
    valid=np.isfinite(x)&np.isfinite(y)&np.isfinite(r)&(r>0); x,y,r,live=x[valid],y[valid],r[valid],live[valid]
    if not len(r) or not np.isfinite(diam) or diam<=0:return {},None
    xy=np.column_stack([x,y]); center=np.median(xy,axis=0); xy-=center; R=diam/2; cr=R*core_fraction
    axis=np.linspace(-cr,cr,grid_size,endpoint=False)+cr/grid_size; mask=axis[:,None]**2+axis[None,:]**2<=cr**2; coverage=np.zeros(mask.shape,dtype=np.int32)
    for (xx,yy),rr in zip(xy,r):
        i0,i1=np.searchsorted(axis,[xx-rr,xx+rr]); j0,j1=np.searchsorted(axis,[yy-rr,yy+rr]);
        if i1>i0 and j1>j0:coverage[j0:j1,i0:i1]+=((axis[i0:i1][None,:]-xx)**2+(axis[j0:j1,None]-yy)**2<=rr**2)
    cov=coverage[mask]; result={'core_coverage':np.mean(cov>0),'core_void':np.mean(cov==0),'core_multiple':np.mean(cov>1), 'n_mechanical_coord':len(r)}
    tree=cKDTree(xy); pairs=tree.query_pairs(2*r.max(),output_type='ndarray')
    result['n_contact_pairs']=0; result['excess_mm2_per_tiller']=0.; result['contact_overlap_mean']=np.nan
    if len(pairs):
        i,j=pairs.T; d=np.linalg.norm(xy[i]-xy[j],axis=1); rs=r[i]+r[j]; touching=d<rs
        result['n_contact_pairs']=int(touching.sum()); result['contact_overlap_mean']=float(np.mean(1-d[touching]/rs[touching])) if touching.any() else np.nan
        result['excess_mm2_per_tiller']=float(np.sum(np.maximum(.9*rs-d,0)**2)*100/len(r))
    result['nearest_sep_ratio']=np.nan
    if len(r)>1:
        d,j=tree.query(xy,k=2); result['nearest_sep_ratio']=median(d[:,1]/(r+r[j[:,1]]))
    radial=np.linalg.norm(xy,axis=1)/R
    result['living_radial_mean']=float(np.mean(radial[live])) if live.any() else np.nan
    result['dead_radial_mean']=float(np.mean(radial[~live])) if (~live).any() else np.nan
    result['diameter']=diam
    ax=col(all_g,'X').to_numpy(); ay=col(all_g,'Y').to_numpy(); ar=col(all_g,'EffectiveFootprintRadius').fillna(col(all_g,'Radius')).to_numpy()
    ok=np.isfinite(ax)&np.isfinite(ay)&np.isfinite(ar)&(ar>0)
    return result,(np.column_stack([ax[ok],ay[ok]])-center,ar[ok],col(all_g,'Status').to_numpy()[ok]==1,cr,center)

def pack_set(job,a):
    g,y=job; rng=np.random.default_rng(a.packing_seed); candidates=g[g.fate=='alive'].sort_values('sim_id'); rows=[]; snapshots=[]
    failed=g[g.fate.isin(['overflow','extinct'])].sort_values('sim_id')
    selected=[]
    for pool,n in [(candidates,a.packing_sims_per_set),(failed,a.packing_failed_sims_per_set)]:
        if len(pool) and n: selected.append(pool.iloc[rng.choice(len(pool),size=min(len(pool),n),replace=False)])
    if not selected:return rows,snapshots
    for _,s in pd.concat(selected).iterrows():
        path=Path(s.set_dir)/'final_sims'/f'tiller_data_sim_num_{int(s.sim_id)}.csv'
        if not path.exists():LOG.warning('No full geometry: %s',path);continue
        yy=y[y.sim_id==s.sim_id] if not y.empty else pd.DataFrame(); diam=dict(zip(yy.time_step,yy.diameter)) if not yy.empty else {}; diam[int(s.final_t)]=s.diameter
        wanted=set(a.packing_years)|{int(s.final_t)}; frames=[]
        try:
            for chunk in pd.read_csv(path,usecols=lambda k:k in {'TimeStep','X','Y','EffectiveFootprintRadius','Radius','Status','InMainComponent'},chunksize=100000):
                chunk=chunk[chunk.TimeStep.isin(wanted)];
                if not chunk.empty:frames.append(chunk)
        except (ValueError,OSError,AttributeError) as e:LOG.warning('Geometry unavailable %s: %s',path,e);continue
        if not frames:continue
        for t,z in pd.concat(frames).groupby('TimeStep'):
            metrics,geo=packing_snapshot(z,diam.get(t,np.nan),a.core_fraction,a.grid_size)
            if not metrics:continue
            row={k:s[k] for k in KEY}; row.update(sim_id=int(s.sim_id),fate=s.fate,time_step=t,terminal=int(t)==int(s.final_t),**metrics); rows.append(row)
            # Store only terminal snapshots for representative visual QA.
            if row['terminal']:
                grid=path.parent/f'necromass_grid_sim_{int(s.sim_id)}.bin'
                if not grid.is_file(): raise FileNotFoundError(grid)
                snapshots.append((row,geo+(grid,)))
    return rows,snapshots

# Fixed absolute scale across all architectures and batches. Values >= 5 g/cm2
# saturate to black; square-root normalization reveals low density structure.
# This is a display choice, not a biological parameter.
NECROMASS_PLOT_MAX_G_CM2=5.0

def read_necromass_grid(path,expected_year=None,expected_mass=None):
    path=Path(path); raw=path.read_bytes()
    if path.suffix=='.zlib': raw=zlib.decompress(raw)
    if len(raw)<24 or raw[:8]!=b'NECRO001': raise ValueError(f'Invalid necromass grid: {path}')
    cell,year,nrows=struct.unpack_from('<diI',raw,8)
    if not np.isclose(cell,.05) or (expected_year is not None and year!=expected_year):
        raise ValueError(f'Unexpected cell size or year: {path}')
    rows=[]; offset=24; total=0.; prev_y=None
    for _ in range(nrows):
        iy,ix,n=struct.unpack_from('<iiI',raw,offset);offset+=12
        if not n or offset+4*n>len(raw) or (prev_y is not None and iy<=prev_y): raise ValueError(f'Invalid grid row: {path}')
        v=np.frombuffer(raw,dtype='<f4',count=n,offset=offset);offset+=4*n
        if not np.isfinite(v).all() or (v<0).any(): raise ValueError(f'Invalid grid density: {path}')
        total+=v.sum(dtype=np.float64)*cell**2; rows.append((iy,ix,v));prev_y=iy
    if offset!=len(raw): raise ValueError(f'Trailing grid bytes: {path}')
    if expected_mass is not None and not np.isclose(total,expected_mass,rtol=2e-6,atol=1e-8):
        raise ValueError(f'Grid mass mismatch: {path}: {total} versus {expected_mass}')
    return cell,rows,total


def draw_representative_packing(ax,geo,year):
    xy,rad,live,cr,center,grid=geo
    cell,rows,_=read_necromass_grid(grid,expected_year=year)
    norm=PowerNorm(gamma=.5,vmin=0,vmax=NECROMASS_PLOT_MAX_G_CM2,clip=True); cmap=plt.get_cmap('Greys')
    # Use actual world-grid cell boundaries translated by the same center as
    # the footprint plot. No smoothing or reconstruction from tiller records.
    if rows:
        ymin=rows[0][0]; ymax=rows[-1][0]+1
        xmin=min(ix for _,ix,v in rows); xmax=max(ix+len(v) for _,ix,v in rows)
        ext=lambda a,b,c,d:(a*cell-center[0],b*cell-center[0],c*cell-center[1],d*cell-center[1])
        if (xmax-xmin)*(ymax-ymin)<=4_000_000:
            image=np.zeros((ymax-ymin,xmax-xmin),dtype=np.float32)
            for iy,ix,v in rows:image[iy-ymin,ix-xmin:ix-xmin+len(v)]=v
            ax.imshow(image,origin='lower',extent=ext(xmin,xmax,ymin,ymax),interpolation='nearest',cmap=cmap,norm=norm,zorder=0)
        else:
            for iy,ix,v in rows:
                ax.imshow(v[None,:],origin='lower',extent=ext(ix,ix+len(v),iy,iy+1),interpolation='nearest',cmap=cmap,norm=norm,zorder=0)
    # Dead footprint outlines leave historical substrate visible; live bases
    # are green, translucent enough to distinguish dense underlying material.
    for mask,face,edge,alpha in [(~live,'none','#a87749',.95),(live,'#318356','#17472e',.85)]:
        patches=[Circle(pos,rr) for pos,rr in zip(xy[mask],rad[mask])]
        if patches: ax.add_collection(PatchCollection(patches,facecolor=face,edgecolor=edge,linewidth=.5,alpha=alpha,zorder=2))
    ax.add_patch(Circle((0,0),cr,fill=False,ls='--',lw=1.1,color='#c95c17',zorder=3))
    ax.autoscale_view();ax.set_aspect('equal');ax.set(xlabel='X (cm), centered',ylabel='Y (cm), centered')
    ax.figure.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,shrink=.8,pad=.03,extend='max',label='Root necromass (g/cm²)')
    ax.legend(handles=[Line2D([],[],marker='o',color='none',markerfacecolor='#318356',markeredgecolor='#17472e',label='Living base'),Line2D([],[],marker='o',color='none',markerfacecolor='none',markeredgecolor='#a87749',label='Dead base'),Line2D([],[],ls='--',color='#c95c17',label='Core')],loc='upper left',fontsize=7,framealpha=.9)


def reference(path,kind):
    if path is None or not path.exists(): return pd.DataFrame()
    # Curasi et al. (2023), paper DOI 10.1111/nph.18751;
    # data DOI 10.5281/zenodo.6896732 (pluck and Fig. S3 packing).
    # Custom --harvest/--packing-reference paths may contain other data;
    # verify their provenance separately.
    try:
        if path.suffix.lower()=='.xlsx':
            f=pd.read_excel(path,sheet_name='pluck' if kind=='harvest' else 'Tussock Packing')
        else:f=pd.read_csv(path)
        f=f.rename(columns={'Avg. Tussock Diameter':'d','# Alive Tillers':'N_alive','# Dead Tillers':'N_dead','diameter':'d','diam':'d','n_alive':'N_alive','n_dead':'N_dead'})
        if not {'d','N_alive'}.issubset(f):raise ValueError('Expected diameter d (cm) and N_alive columns')
        out=pd.DataFrame({'diameter':col(f,'d'),'n_alive':col(f,'N_alive'),'dead_mechanical':col(f,'N_dead')}).dropna(subset=['diameter','n_alive'])
        out=out[(out.diameter>0)&(out.n_alive>=0)]; area=np.pi*(out.diameter/2)**2
        out['living_density']=out.n_alive/area;out['dead_density']=out.dead_mechanical/area
        out['living_fraction']=div(out.n_alive,out.n_alive+out.dead_mechanical);out['dataset']=kind
        out['source_file']=str(path.resolve())
        return out
    except Exception as e:LOG.warning('Reference %s: %s',path,e);return pd.DataFrame()

def empirical_residuals(f,ref):
    rows=[]
    if ref.empty:return pd.DataFrame()
    for dataset,g in ref.groupby('dataset'):
        for metric in ['n_alive','dead_mechanical']:
            n=col(g,metric); obs=g[n.gt(0)&g.diameter.gt(0)];
            if len(obs)<3 or obs.diameter.nunique()<2:continue
            b,intercept=np.polyfit(np.log(obs.diameter),np.log(col(obs,metric)),1)
            resid=np.log(col(obs,metric))-(intercept+b*np.log(obs.diameter)); sd=float(resid.std(ddof=2));
            for sk,sim in f[f.fate=='alive'].groupby('set_key'):
                nn=col(sim,metric);valid=sim.diameter.gt(0)&nn.notna();inside=valid&sim.diameter.between(obs.diameter.min(),obs.diameter.max());positive=inside&nn.gt(0)
                predicted=np.exp(intercept+b*np.log(sim.loc[inside,'diameter'])); fold=nn[inside]/predicted
                z=(np.log(nn[positive])-(intercept+b*np.log(sim.loc[positive,'diameter'])))/sd if sd>0 else pd.Series(dtype=float)
                row={k:sim[k].iloc[0] for k in KEY};row.update(dataset=dataset,metric=metric,reference_n=len(obs),diameter_min_cm=obs.diameter.min(),diameter_max_cm=obs.diameter.max(),power_law_intercept=float(np.exp(intercept)),power_law_exponent=b,reference_log_residual_sd=sd,n_valid=int(valid.sum()),n_in_range=int(inside.sum()),n_zero_in_range=int((inside&nn.eq(0)).sum()),median_observed_to_expected_count=median(fold),median_standardized_log_residual=median(z));rows.append(row)
    return pd.DataFrame(rows)

def save(fig,path,a):
    path.parent.mkdir(parents=True,exist_ok=True); fig.tight_layout(rect=(0,.12,1,1) if fig.legends else None);fig.savefig(path,dpi=a.plot_dpi,bbox_inches='tight');plt.close(fig)

def clean_ax(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.16)

def short(q):return q.replace('centered_gaussian','Gauss').replace('full_quadratic','Quad').replace('radial_hinge','Hinge').replace('exponential','Exp').replace('logarithmic','Log').replace('quadratic','Quad').replace('linear','Lin').replace('none','None')

def safe_name(q):return re.sub(r'[^A-Za-z0-9_.-]+','_',q)

def line(ax,g,m):
    c=m+'_median';l=m+'_q10';h=m+'_q90'
    if c not in g or not col(g,c).notna().any():return False
    g=g.sort_values('time_step'); x=col(g,'time_step').to_numpy(float);v=col(g,c).to_numpy(float);lo=col(g,l).to_numpy(float);hi=col(g,h).to_numpy(float)
    ax.plot(x,v,lw=1.7,color='#246b92');ax.fill_between(x,lo,hi,alpha=.18,color='#246b92');return True

def panel(fig,axes,g,metrics):
    for ax,(m,label) in zip(axes.flat,metrics):
        if not line(ax,g,m):ax.set_axis_off();continue
        ax.set_title(label,loc='left',fontsize=10);ax.set_xlabel('Year');clean_ax(ax)
        if m.endswith('fraction') or m.startswith('core_'):ax.set_ylim(0,1.02)
    for ax in list(axes.flat)[len(metrics):]:ax.set_axis_off()

PARETO_OBJECTIVES = [
    'prop_extinct_mean', 'prop_overflow_mean',
    'diameter_w1_normalized_median_across_sets',
]


def add_pareto(summary):
    """Nondominated sorting across completed mechanisms; all three objectives minimized.

    Diameter is conditional on successful survivors. Missing diameter fits are
    not zero and do not enter the median; their count is reported explicitly.
    Fate proportions give each physical parameter set equal weight. A mechanism
    with no finite fit or incomplete final fates cannot enter the frontier.
    Exact ties remain nondominated. No packing or maturation targets are used.
    """
    out=summary.copy()
    x=out[PARETO_OBJECTIVES].to_numpy(dtype=float)
    eligible=np.isfinite(x).all(axis=1) & out.prop_incomplete_mean.eq(0).to_numpy()
    out['pareto_eligible']=eligible
    out['pareto_exclusion_reason']=np.where(out.prop_incomplete_mean.gt(0), 'incomplete endpoints', np.where(~np.isfinite(x).all(axis=1), 'missing fate or survivor diameter fit', ''))
    out['pareto_layer']=pd.Series(pd.NA,index=out.index,dtype='Int64')
    out['pareto_dominated_by']=pd.Series(pd.NA,index=out.index,dtype='Int64')
    ix=np.flatnonzero(eligible)
    if len(ix):
        v=x[ix]
        # dominates[i,j]: candidate i is no worse in every objective and
        # strictly better in at least one. Compare in 3-D, not the 2-D plot.
        dominates=(v[:,None,:]<=v[None,:,:]).all(axis=2)&(v[:,None,:]<v[None,:,:]).any(axis=2)
        out.loc[out.index[ix],'pareto_dominated_by']=dominates.sum(axis=0)
        remaining=np.ones(len(ix),dtype=bool); layer=1
        while remaining.any():
            current=np.flatnonzero(remaining)
            front=current[~dominates[np.ix_(current,current)].any(axis=0)]
            out.loc[out.index[ix[front]],'pareto_layer']=layer
            remaining[front]=False; layer+=1
    out['pareto_optimal']=out.pareto_layer.eq(1).fillna(False).astype(bool)
    return out


def plot_pareto(a,summary,path,title):
    """Two projections of the same 3-objective frontier, not 2-D frontiers."""
    g=summary[summary.pareto_eligible].copy()
    if g.empty:
        LOG.warning('Pareto plot skipped: no mechanisms with finite fit and complete fates')
        return
    front=g[g.pareto_optimal].sort_values('rank')
    fig,axs=plt.subplots(1,2,figsize=(12,5.5))
    y=g[PARETO_OBJECTIVES[2]]
    for ax,xcol,other,label in [(axs[0],PARETO_OBJECTIVES[0],PARETO_OBJECTIVES[1],'Extinction'),(axs[1],PARETO_OBJECTIVES[1],PARETO_OBJECTIVES[0],'Overflow')]:
        # Both projections show the third objective through marker area.
        ax.scatter(g[xcol]*100,y,s=35+220*g[other],c='#a1aab3',alpha=.65,label='Other eligible',clip_on=False)
        ax.scatter(front[xcol]*100,front[PARETO_OBJECTIVES[2]],s=35+220*front[other],c='#287d5a',edgecolors='#174b36',linewidths=1.1,label='Pareto front',clip_on=False)
        # Numbered rank labels cross-reference the shortlist CSV and avoid
        # long functional-form labels obscuring the scatter.
        for i,(_,r) in enumerate(front.iterrows()):
            ax.annotate(str(int(r['rank'])),(r[xcol]*100,r[PARETO_OBJECTIVES[2]]),xytext=(5,5+5*(i%3)),textcoords='offset points',fontsize=8,color='#174b36')
        ax.set(xlabel=f'Mean {label.lower()} (%)',ylabel='Median normalized survivor diameter W1')
        ax.set_xlim(0,max(5,107*float(g[xcol].max())))
        clean_ax(ax)
    axs[0].legend(loc='best',fontsize=8)
    # For small frontiers, print functional-form names directly in the figure.
    names='  |  '.join(f'{int(r["rank"])}: {short(r.question)}' for _,r in front.head(8).iterrows())
    if len(front)>8:names+=f'  |  +{len(front)-8} more (see CSV)'
    names+=f'  |  {len(summary)-len(g)} excluded (missing fit/incomplete fates; see CSV)'
    import textwrap
    fig.suptitle(title+' | three-objective Pareto screening\nLower is better; size = other fate fraction; labels = existing score rank',fontsize=12)
    fig.text(.5,.01,'\n'.join(textwrap.wrap(names,110)),ha='center',va='bottom',fontsize=8)
    fig.tight_layout(rect=(0,.10,1,.90));path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=a.plot_dpi,bbox_inches='tight');plt.close(fig)


def make_plots(a,summary,sets,f,yq,pack,ref,snapshots,history,obs_by):
    out=a.out_dir/'plots'; title=a.title or a.h_dir.name
    order=summary.question.tolist(); chosen=[q for q in order if q in a.questions] if a.questions else order[:a.top_n] if a.top_n>0 else order
    plot_pareto(a,summary,out/'pareto_fate_vs_diameter.png',title)
    # One overview for all mechanisms; no illegible 49-line overlays.
    fig,ax=plt.subplots(figsize=(9,max(3.5,.31*len(order)+1.6)));base=np.zeros(len(order));pos=np.arange(len(order))
    for fate,color in zip(FATES,COLORS):
        v=summary['prop_'+fate+'_mean'].to_numpy(float);ax.barh(pos,v,left=base,label=fate,color=color);base+=v
    ax.set_yticks(pos,labels=[short(q) for q in order]);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xlabel('Mean fraction across parameter sets');ax.set_title(title+' | final simulation fates');ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.01));save(fig,out/'01_fates.png',a)
    metrics=[('diameter_w1_cm','Survivor diameter W1 (cm)'),('best_training_loss','Best training loss'),('radial_growth_0_25_cm_yr','Radial growth 0–25 yr'),('radial_growth_25_50_cm_yr','Radial growth 25–50 yr'),('radial_growth_50_100_cm_yr','Radial growth 50–100 yr'),('radial_growth_100_200_cm_yr','Radial growth 100–200 yr')]
    metrics=[(m,l) for m,l in metrics if col(sets,m).notna().any()]
    if metrics:
        fig,axes=plt.subplots(1,len(metrics),figsize=(3.1*len(metrics)+2,max(4,.32*len(order)+1.5)),sharey=True,squeeze=False)
        for ax,(m,label) in zip(axes.flat,metrics):
            for i,q in enumerate(order):
                v=finite(col(sets[sets.question==q],m));
                if len(v):ax.scatter(v,np.full(len(v),i),s=9,alpha=.35,color='#246b92');ax.plot(np.median(v),i,'|',color='black',ms=10)
            ax.set_title(label,fontsize=9);clean_ax(ax)
            if m.startswith('radial'):ax.axvline(0,color='grey',lw=.8)
        axes[0,0].set_yticks(pos,labels=[short(q) for q in order]);axes[0,0].invert_yaxis();fig.suptitle(title+' | fit and age-specific growth');save(fig,out/'02_fit_and_growth.png',a)
    if not yq.empty:
        specs=[('diameter','Connected diameter (cm)'),('n_alive','Living tillers'),('dead_mechanical','Mechanical dead tillers'),('living_density','Living density (cm⁻²)'),('living_fraction','Living fraction'),('diameter_growth_10yr','10-year radial growth (cm/year)')]
        specs += [('diameter_all','Total diameter (cm)'),('n_connected_components','Connected components'),('largest_component_fraction','Largest component fraction')]
        fig,axs=plt.subplots(3,3,figsize=(12,10));handles={}
        for ax,(m,label) in zip(axs.flat,specs):
            for i,q in enumerate(chosen):
                g=yq[yq.question==q].sort_values('time_step');c=m+'_median'
                if c not in g or not col(g,c).notna().any():continue
                ln=ax.plot(g.time_step,col(g,c),label=short(q),color=plt.get_cmap('tab20')(i%20),lw=1.5)[0];handles[q]=ln
            if not ax.has_data():ax.set_axis_off();continue
            ax.set(title=label,xlabel='Year');clean_ax(ax)
        if handles:
            fig.legend(list(handles.values()),[short(q) for q in handles],loc='lower center',ncol=min(4,len(handles)),fontsize=8);fig.suptitle(title+' | survivor development comparison');fig.subplots_adjust(bottom=.17);save(fig,out/'03_development_comparison.png',a)
        else:plt.close(fig)
    if not pack.empty:
        terminal=pack[pack.terminal]; specs=[('core_void','Core void fraction'),('core_multiple','Core multiple coverage'),('contact_overlap_mean','Relative contact overlap'),('excess_mm2_per_tiller','Excess overlap (mm²/tiller)')]
        fig,axs=plt.subplots(1,4,figsize=(13,max(4,.35*len(order)+1.6)),sharey=True)
        for ax,(m,label) in zip(axs,specs):
            for i,q in enumerate(order):
                for fate,color in zip(FATES,COLORS):
                    v=finite(col(terminal[(terminal.question==q)&(terminal.fate==fate)],m));
                    if len(v):ax.scatter(v,np.full(len(v),i),s=17,alpha=.55,color=color);ax.plot(np.median(v),i,'|',color=color,ms=11)
            ax.set_title(label,fontsize=9);clean_ax(ax)
        axs[0].set_yticks(pos,labels=[short(q) for q in order]);axs[0].invert_yaxis();fig.suptitle(title+' | terminal packing (sampled; failures at earlier ages)\nGreen: completed survivors; red: extinct; orange: overflow');save(fig,out/'04_terminal_packing.png',a)
    # Separate trajectory panels per mechanism, survivor-conditioned (fates are shown separately).
    for q in chosen:
        gg=yq[yq.question==q] if not yq.empty else pd.DataFrame(); qdir=out/'mechanisms'/safe_name(q)
        if not gg.empty:
            metrics=[(m,TRAJ[m]) for m in ['diameter','diameter_all','n_alive_all','n_mechanical_all','n_connected_components','largest_component_fraction','n_alive','dead_mechanical','living_density','dead_density','living_fraction','births','deaths','diameter_growth_10yr','annual_root_input_g','total_root_necro_mass','total_live_leaf_mass_g','total_live_root_mass_g','mean_live_root_mass_per_tiller_g'] if m+'_median' in gg and col(gg,m+'_median').notna().any()]
            if metrics:
                fig,axs=plt.subplots(int(np.ceil(len(metrics)/3)),3,figsize=(12,3.1*np.ceil(len(metrics)/3)),squeeze=False)
                panel(fig,axs,gg,metrics);fig.suptitle(short(q)+' | surviving trajectories\nMedian set; 10–90% across physical sets');save(fig,qdir/'development.png',a)
        ss=sets[sets.question==q];ff=f[(f.question==q)&(f.fate=='alive')]
        if not ff.empty:
            fig,axes=plt.subplots(2,2,figsize=(10,7));
            for ax,m,label in zip(axes.flat,['n_alive','living_density','dead_mechanical','living_fraction'],['Living count','Living tillers / cm²','Dead count (mechanically active)','Living fraction']):
                for k,g in ref.groupby('dataset') if not ref.empty else []:
                    v=col(g,m);keep=v.notna()&g.diameter.gt(0)
                    if keep.any():ax.scatter(g.loc[keep,'diameter'],v[keep],marker='x',s=35,label='Field: '+k)
                v=col(ff,m);keep=v.notna()&ff.diameter.gt(0);ax.scatter(ff.loc[keep,'diameter'],v[keep],s=12,alpha=.3,color='#246b92',label='Simulated survivors');ax.set(xlabel='Diameter (cm)',ylabel=label);clean_ax(ax)
                if m=='living_fraction':ax.set_ylim(0,1.02)
                if ax.has_data():ax.legend(fontsize=7)
                else:ax.set_axis_off()
            fig.suptitle(short(q)+' | terminal architecture (field dead counts are not retirement-calibrated)');save(fig,qdir/'empirical_architecture.png',a)
            obs=np.concatenate([obs_by[k] for k in ss.set_key]) if len(ss) else np.array([])
            if len(obs) and ff.diameter.notna().any():
                fig,ax=plt.subplots(figsize=(6,4))
                for v,label in [(obs,'Training diameters (pooled)'),(finite(ff.diameter),'Surviving simulations')]:
                    v=np.sort(v);ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=label)
                ax.set(xlabel='Diameter (cm)',ylabel='Empirical CDF',title=short(q)+' | diameter fit');ax.legend();clean_ax(ax);save(fig,qdir/'diameter_ecdf.png',a)
        if not pack.empty:
            pg=pack[(pack.question==q)&(pack.fate=='alive')];
            if not pg.empty:
                pg=stats_by(pg, ['set_key','time_step'],list(PACK)); pg=stats_by(pg,['time_step'],[m+'_median' for m in PACK]);pg=pg.rename(columns={m+'_median_'+s:m+'_'+s for m in PACK for s in ['median','q10','q90','n']})
                fig,axs=plt.subplots(3,3,figsize=(12,9),squeeze=False);panel(fig,axs,pg,list(PACK.items()));fig.suptitle(short(q)+' | coordinate-based packing (sampled survivors)');save(fig,qdir/'packing.png',a)
                choices=[(r,z) for r,z in snapshots if r['question']==q and r['fate']=='alive']
                if choices:
                    target=median([r['core_void'] for r,z in choices]);r,z=min(choices,key=lambda rz:abs(rz[0]['core_void']-target));fig,ax=plt.subplots(figsize=(7,6))
                    draw_representative_packing(ax,z,int(r['time_step']));ax.set(title=f'{short(q)} | year {r["time_step"]}\n{r["set_id"]}, sim {r["sim_id"]}; core void {r["core_void"]:.1%}')
                    save(fig,qdir/'representative_packing.png',a)
    for q in chosen:
        for fate in ['overflow','extinct']:
            options=[(r,z) for r,z in snapshots if r['question']==q and r['fate']==fate]
            if not options:continue
            target=median([r['core_void'] for r,z in options]);r,z=min(options,key=lambda rz:abs(rz[0]['core_void']-target));fig,ax=plt.subplots(figsize=(7,6))
            draw_representative_packing(ax,z,int(r['time_step']));ax.set(title=f'{short(q)} | {fate} at terminal year {r["time_step"]}\n{r["set_id"]}, sim {r["sim_id"]}')
            save(fig,out/'mechanisms'/safe_name(q)/f'representative_{fate}.png',a)
    if not history.empty:
        fig,ax=plt.subplots(figsize=(8,5));
        for q in chosen:
            h=history[history.question==q];
            if h.empty:continue
            z=h.groupby('iteration').best_loss.median();ax.plot(z.index,z.values,label=short(q))
        if ax.has_data():ax.set(xlabel='Evaluation',ylabel='Median best-so-far training loss',title=title+' | optimizer convergence');ax.legend(fontsize=7);clean_ax(ax);save(fig,out/'05_optimizer_convergence.png',a)
        else:plt.close(fig)

def main():
    a=args_parse();a.h_dir=a.h_dir.resolve();a.out_dir=a.out_dir or a.h_dir/('higher_level_comparison_'+(a.ecotype or 'all_ecotypes')+'_v3');a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.grid_size<20 or not 0<a.core_fraction<=1 or a.packing_sims_per_set<0 or a.packing_failed_sims_per_set<0 or a.top_n<0:raise ValueError('Invalid packing/plot options')
    logging.basicConfig(level=getattr(logging,a.log_level.upper()),format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(a.log_file or a.out_dir/'higher_level_comparison.log',mode='w')])
    jobs=list(discover(a));LOG.info('Found %d physical sets',len(jobs));workers=a.workers or min(8,(__import__('os').cpu_count() or 1));
    def write(df,name):
        path=a.out_dir/(name+'.csv');tmp=path.with_suffix('.tmp');df.to_csv(tmp,index=False);tmp.replace(path)
    with ProcessPoolExecutor(max_workers=max(1,workers)) as pool:
        results=[]
        for i,res in enumerate(pool.map(partial(load_set_with_metrics,a=a),jobs),1):
            results.append(res)
            if i%max(1,a.progress_every)==0 or i==len(jobs):LOG.info('Loaded and calculated metrics for %d/%d sets',i,len(jobs))
    f=concat([r[0] for r in results]);y=concat([r[1] for r in results]);h=concat([r[2] for r in results]);inventory=pd.DataFrame([r[3] for r in results]);obs_by={r[3]['set_key']:r[4] for r in results};write(inventory,'input_inventory')
    if f.empty:raise SystemExit('No completed final simulation sets; see input_inventory.csv. Check --years and completion files.')
    # Same physical set gets one vote even if batches reuse set_001.
    sets=concat([r[5] for r in results]).sort_values('set_key').reset_index(drop=True)
    rows=[]
    for q,g in sets.groupby('question'):
        row={'question':q,'n_sets':len(g),'n_sims':int(g.n_sims.sum()),'n_survivors':int(g.n_survivors.sum()),'accepted_set_fraction':g.passes_gate.mean()}
        for fate in FATES:row['prop_'+fate+'_mean']=g['prop_'+fate].mean()
        scores=col(g,'comparison_score'); row['n_sets_with_diameter_fit']=int(g.diameter_fit_available.sum());row['score_median']=median(scores);row['score_q90']=scores.quantile(.9);row['robust_score']=row['score_median']+a.q90_weight*row['score_q90']
        for m in ['diameter_w1_cm','diameter_w1_normalized','best_training_loss','living_density_median','dead_density_median','living_fraction_median']:row[m+'_median_across_sets']=median(col(g,m))
        rows.append(row)
    summary=pd.DataFrame(rows).sort_values(['accepted_set_fraction','robust_score'],ascending=[False,True],na_position='last');summary.insert(0,'rank',np.arange(1,len(summary)+1));
    summary=add_pareto(summary)
    shortlist_columns=['rank','question','pareto_eligible','pareto_optimal','pareto_layer','pareto_dominated_by','pareto_exclusion_reason','n_sets','n_sets_with_diameter_fit','n_sims','n_survivors','prop_alive_mean','prop_extinct_mean','prop_overflow_mean','prop_incomplete_mean','diameter_w1_normalized_median_across_sets','robust_score','accepted_set_fraction']
    shortlist=summary[shortlist_columns].sort_values(['pareto_layer','rank'],na_position='last')
    write(shortlist,'pareto_h2_candidates')
    LOG.info('Pareto front: %d of %d eligible mechanisms; %d mechanisms total',int(summary.pareto_optimal.sum()),int(summary.pareto_eligible.sum()),len(summary))
    if summary.pareto_optimal.any():
        LOG.info('H2 front candidates: %s',', '.join(shortlist.loc[shortlist.pareto_optimal,'question']))

    # Both survivor-only and observed-at-year trajectories are explicitly exported.
    ysets=[];yquestions=[]
    if not y.empty:
        for cohort,frame in [('survivors',y[y.fate=='alive']),('observed',y)]:
            if frame.empty:continue
            ss=stats_by(frame,KEY+['time_step'],list(TRAJ));counts=frame.groupby(KEY+['time_step']).sim_id.nunique().rename('n_sims_observed').reset_index();ss=ss.merge(counts,on=KEY+['time_step']);ss['cohort']=cohort;ysets.append(ss)
            qq=stats_by(ss,['question','time_step'],[m+'_median' for m in TRAJ]);qq=qq.rename(columns={m+'_median_'+s:m+'_'+s for m in TRAJ for s in ['median','q10','q90','n']});counts=ss.groupby(['question','time_step']).agg(n_sets_observed=('set_key','nunique'),n_sims_observed=('n_sims_observed','sum')).reset_index();qq=qq.merge(counts,on=['question','time_step']);qq['cohort']=cohort;yquestions.append(qq)
    ys=concat(ysets);yq=concat(yquestions)
    refs=[]
    for kind,provided,name,xlsx in [('harvest',a.harvest,'eriophorum_tiller_count_diameter.csv','all_data.xlsx'),('packing',a.packing_reference,'eriophorum_tiller_packing.csv','figS3.xlsx')]:
        path=provided or next((p for p in [a.input_data/name,a.input_data/xlsx] if p.exists()),None);ref=reference(path,kind)
        if not ref.empty:refs.append(ref)
        else:LOG.info('No usable %s empirical reference; skipping that overlay',kind)
    ref=concat(refs);write(empirical_residuals(f,ref),'empirical_count_residuals_by_set');packrows=[];snapshots=[]
    if not a.skip_packing and (a.packing_sims_per_set or a.packing_failed_sims_per_set):
        for i,(sk,g) in enumerate(f.groupby('set_key'),1):
            yy=y[y.set_key==sk] if not y.empty else pd.DataFrame();rr,ss=pack_set((g,yy),a);packrows.extend(rr);snapshots.extend(ss)
            if i%max(1,a.progress_every)==0:LOG.info('Packing: %d sets',i)
    pack=pd.DataFrame(packrows)
    if not pack.empty:
        terminal=pack[pack.terminal];p=stats_by(terminal[terminal.fate=='alive'],KEY,list(PACK));
        if not p.empty:sets=sets.merge(p,on=KEY,how='left',suffixes=('','_packing'))
        pp=stats_by(terminal,KEY+['fate'],list(PACK));write(stats_by(pp,['question','fate'],[m+'_median' for m in PACK]),'packing_terminal_by_question')
    write(sets,'parameter_set_metrics_and_scores');write(summary,'question_model_selection_summary');write(ys,'yearly_summary_by_parameter_set');write(yq,'yearly_summary_by_question');write(pack,'packing_by_simulation_year');write(ref,'empirical_reference');
    if not h.empty:write(h,'optimizer_history_all_rows')
    if not a.skip_large_compiled_csvs:write(f,'final_simulation_summaries_compiled');write(y,'yearly_simulation_summaries_compiled')
    if not a.skip_plots:make_plots(a,summary,sets,f,yq[yq.cohort=='survivors'] if not yq.empty else yq,pack,ref,snapshots,h,obs_by)
    LOG.info('Finished: %d completed sets, %d final sims, %d yearly rows, %d coordinate snapshots',len(sets),len(f),len(y),len(pack));LOG.info('Results: %s',a.out_dir)

if __name__=='__main__':main()
