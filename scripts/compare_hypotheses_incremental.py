#!/usr/bin/env python3
"""Incremental H1 analysis. Install beside compare_hypotheses.py (v3).
Append one cumulative CSV per data type; prune only committed raw geometry.
Linux/POSIX; run one collector per H1 directory, and never refit archived sets
in place. A persistent output directory on disk is required.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import fcntl
import hashlib
import json
import logging
import os
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import compare_hypotheses as base

LOG = logging.getLogger('incremental')
KEY = base.KEY
STATS = ('median', 'q10', 'q90', 'n')
MANIFEST = 'archive_manifest'
PARAMS = ['leaf_offset', 'reproduction_cost', 'competition_radius_cm', 'necromass_radius_cm', 'k_competition_survival', 'k_competition_reproduction', 'beta_necromass_survival', 'beta_necromass_reproduction']
HISTORY = ('loss iteration fit_loss_raw diameter_sd_loss_raw tiller_count_diameter_loss_raw '
           'extinct_frac_raw early_extinction_loss_raw overflow_frac_raw fit_loss_weighted '
           'diameter_sd_loss_weighted tiller_count_diameter_loss_weighted extinct_loss_weighted '
           'early_extinction_loss_weighted overflow_loss_weighted obs_std n_fit_sims n_joint_sims '
           'missing_frac diameter_sd_weight tiller_count_diameter_weight extinct_frac_weight '
           'early_extinction_weight overflow_frac_weight spatial_reproduction_loss_raw '
           'spatial_mortality_loss_raw spatial_reproduction_loss_weighted spatial_mortality_loss_weighted '
           'mean_birth_radial_percentile mean_death_radial_percentile n_birth_spatial_sims '
           'n_death_spatial_sims n_birth_events n_death_events loss_without_spatial '
           'spatial_reproduction_weight spatial_mortality_weight').split()


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--h-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path)
    p.add_argument('--sets-per-chunk', type=int, default=100)
    p.add_argument('--sets-per-question', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--watch', action='store_true')
    p.add_argument('--poll-seconds', type=float, default=60)
    p.add_argument('--flush', action='store_true', help='Also process a short chunk of COMPLETE questions.')
    p.add_argument('--max-chunks', type=int, default=0, help='0: no limit.')
    p.add_argument('--delete-raw', action='store_true', help='Delete committed coordinate CSVs and terminal grid files; keep compressed representative grids.')
    p.add_argument('--delete-logs', action='store_true', help='Also delete committed sim logs; requires --delete-raw.')
    p.add_argument('--settle-seconds', type=float, default=30)
    p.add_argument('--plot-every', type=int, default=1, help='Refresh plots every N chunks; 0: only at exit.')
    p.add_argument('--plots-only', action='store_true', help='Rebuild cumulative CSV views and plots; no archive/cleanup.')
    p.add_argument('--skip-plots', action='store_true')
    p.add_argument('--top-n', type=int, default=8, help='Detailed plots for top N; 0: all (expensive).')
    p.add_argument('--overview-n', type=int, default=25, help='Maximum questions per overview page.')
    p.add_argument('--all-overview-pages', action='store_true', help='Paginate overview plots for every architecture, otherwise top page only.')
    p.add_argument('--questions', nargs='+')
    p.add_argument('--ecotype', default='')
    p.add_argument('--title')
    p.add_argument('--plot-dpi', type=int, default=150)
    p.add_argument('--years', type=int, default=200)
    p.add_argument('--input-data', type=Path, default=Path('input_data'))
    p.add_argument('--harvest', type=Path)
    p.add_argument('--packing-reference', type=Path)
    p.add_argument('--packing-years', nargs='+', type=int, default=[10,25,50,100,200])
    p.add_argument('--packing-sims-per-set', type=int, default=1)
    p.add_argument('--packing-failed-sims-per-set', type=int, default=1)
    p.add_argument('--packing-seed', type=int, default=123)
    p.add_argument('--grid-size', type=int, default=200)
    p.add_argument('--core-fraction', type=float, default=.7)
    p.add_argument('--min-alive', type=float)
    p.add_argument('--max-extinct', type=float)
    p.add_argument('--max-overflow', type=float)
    p.add_argument('--weight-diameter', type=float, default=1.)
    p.add_argument('--weight-extinct', type=float, default=1.)
    p.add_argument('--weight-overflow', type=float, default=1.)
    p.add_argument('--missing-diameter-penalty', type=float, default=5.)
    p.add_argument('--q90-weight', type=float, default=.5)
    p.add_argument('--compile-yearly', action='store_true', help='Also append ALL individual annual summary rows (large).')
    a = p.parse_args()
    a.h_dir = a.h_dir.resolve()
    a.out_dir = (a.out_dir or a.h_dir.parent / (a.h_dir.name+'-incremental')).resolve()
    a.input_data = a.input_data.resolve()
    if a.sets_per_question < 1 or a.sets_per_chunk < a.sets_per_question:
        p.error('chunk must fit at least one entire question')
    if a.workers < 1 or a.overview_n < 1 or a.top_n < 0 or a.plot_every < 0 or a.max_chunks < 0:
        p.error('invalid worker/plot/chunk option')
    if a.poll_seconds <= 0 or a.settle_seconds < 0 or a.grid_size < 20 or not 0 < a.core_fraction <= 1:
        p.error('invalid polling/packing options')
    if a.packing_sims_per_set < 1 or a.packing_failed_sims_per_set < 1:
        p.error('retain at least one geometry sample per available fate pool')
    if a.delete_logs and not a.delete_raw:
        p.error('--delete-logs requires --delete-raw')
    if not a.h_dir.is_dir() or a.out_dir == a.h_dir:
        p.error('H1 directory must exist; archive directory must be distinct')
    return a


def syncdir(p):
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def atomic_json(p, obj):
    tmp = p.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, sort_keys=True)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p); syncdir(p.parent)


def atomic_csv(p, df):
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        df.to_csv(f, index=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p); syncdir(p.parent)


def csvpath(a, name): return a.out_dir / (name + '.csv')


def readcsv(a, name, **kw):
    p = csvpath(a, name)
    if not p.exists() or not p.stat().st_size: return pd.DataFrame()
    try: return pd.read_csv(p, **kw)
    except pd.errors.EmptyDataError: return pd.DataFrame()


def recover(a):
    journal = a.out_dir / '.pending.json'
    if not journal.exists(): return
    offsets = json.loads(journal.read_text())
    for name, size in offsets.items():
        p = csvpath(a, name)
        if size is None:
            p.unlink(missing_ok=True)
        else:
            if not p.exists() or p.stat().st_size < size:
                raise RuntimeError(f'Cannot recover archive: {p} is missing/truncated')
            with p.open('r+b') as f:
                f.truncate(size); f.flush(); os.fsync(f.fileno())
    syncdir(a.out_dir)
    journal.unlink(); syncdir(a.out_dir)
    LOG.warning('Rolled back an interrupted CSV append; raw data was not deleted.')


def append_transaction(a, tables):
    """Journal byte offsets before appends, fsync everything, then commit.
    A crash before commit rolls back all CSVs, including the manifest.
    """
    tables = {k:v for k,v in tables.items() if not v.empty}
    if not tables: return
    offsets = {}
    aligned = {}
    for name, df in tables.items():
        p = csvpath(a, name)
        offsets[name] = p.stat().st_size if p.exists() else None
        if offsets[name]:
            with p.open(newline='') as f: cols = next(csv.reader(f))
            extra = set(df.columns) - set(cols)
            if extra:
                raise RuntimeError(f'{name}: new columns {sorted(extra)}; refusing lossy append')
            df = df.reindex(columns=cols)
        aligned[name] = df
    journal = a.out_dir / '.pending.json'
    atomic_json(journal, offsets)
    try:
        for name, df in aligned.items():
            with csvpath(a,name).open('a', newline='') as f:
                df.to_csv(f, index=False, header=not offsets[name])
                f.flush(); os.fsync(f.fileno())
        syncdir(a.out_dir)
        journal.unlink(); syncdir(a.out_dir)
    except BaseException:
        # Never prune on failed writes. If disk recovery itself fails, retain journal.
        recover(a)
        raise


def stamp(p):
    s = p.stat()
    return [s.st_size, s.st_mtime_ns, s.st_ino, s.st_dev]


def last_csv_line(p):
    with p.open('rb') as f:
        header = f.readline().decode().strip().split(',')
        f.seek(0, 2); end = f.tell()
        f.seek(max(0,end-65536)); tail = f.read()
        if not tail.endswith(b'\n') or not tail.strip(): raise ValueError(f'incomplete file: {p}')
        last = tail.splitlines()[-1].decode().split(',')
    if len(header) != len(last) or header == last:
        raise ValueError(f'missing or malformed final coordinate row: {p}')
    return dict(zip(header,last))


def fixed_stats(df, keys, metrics):
    out = base.stats_by(df, keys, metrics)
    return out.reindex(columns=list(keys)+[m+'_'+s for m in metrics for s in STATS])


def geometry(a, f, y):
    """Same sample selection and packing definition as v3, with strict count checks."""
    rng = np.random.default_rng(a.packing_seed)
    rows, snaps = [], []
    candidates = f[f.fate=='alive'].sort_values('sim_id')
    failed = f[f.fate.isin(['overflow','extinct'])].sort_values('sim_id')
    selected = []
    for pool,n in [(candidates,a.packing_sims_per_set),(failed,a.packing_failed_sims_per_set)]:
        if len(pool): selected.append(pool.iloc[rng.choice(len(pool),size=min(len(pool),n),replace=False)])
    for _,s in base.concat(selected).iterrows():
        sid = int(s.sim_id); terminal = int(s.final_t)
        path = Path(s.set_dir)/'final_sims'/f'tiller_data_sim_num_{sid}.csv'
        yy = y[y.sim_id==sid].set_index('time_step')
        wanted = sorted(({k for k in a.packing_years if 0<=k<=terminal}) | {terminal})
        frames=[]
        for chunk in pd.read_csv(path, usecols=lambda k:k in {'TimeStep','X','Y','EffectiveFootprintRadius','Radius','Status','InMainComponent'}, chunksize=100000):
            chunk=chunk[chunk.TimeStep.isin(wanted)]
            if len(chunk): frames.append(chunk)
        z=base.concat(frames)
        if z.empty or set(z.TimeStep.unique()) != set(wanted):
            raise ValueError(f'missing geometry years in {path}')
        for t,g in z.groupby('TimeStep'):
            yr=yy.loc[t]
            rad=base.col(g,'EffectiveFootprintRadius').fillna(base.col(g,'Radius'))
            status=base.col(g,'Status')
            if (len(g)!=int(yr.n_total) or int((rad>0).sum())!=int(yr.n_mechanical_all)
                or int((status==1).sum())!=int(yr.n_alive_all) or not status.isin([0,1]).all()
                or not np.isfinite(g[['X','Y']].to_numpy(float)).all()
                or not np.isfinite(rad).all() or (rad<0).any()
                or 'InMainComponent' not in g
                or int(base.col(g,'InMainComponent').eq(1).sum())!=int(yr.n_mechanical)
                or int((base.col(g,'InMainComponent').eq(1)&status.eq(1)).sum())!=int(yr.n_alive)):
                raise ValueError(f'coordinate/summary mismatch: {path} year {t}')
            metrics,geo=base.packing_snapshot(g,float(yr.diameter),a.core_fraction,a.grid_size)
            # Empty or zero-diameter geometries have no defined packing metric.
            if not metrics: continue
            row={k:s[k] for k in KEY}; row.update(sim_id=sid,fate=s.fate,time_step=int(t),terminal=int(t)==terminal,**metrics)
            rows.append(row)
            if row['terminal']:
                xy,r,live,cr,center=geo
                raw_grid=path.parent/f'necromass_grid_sim_{sid}.bin'
                base.read_necromass_grid(raw_grid,expected_year=int(t),expected_mass=float(s.total_root_necro_mass))
                # Content-addressed compressed sidecar. Commit its path with the
                # geometry CSV; raw grid/geometry is never pruned before commit.
                # Interrupted archive attempts may leave harmless unreferenced blobs.
                raw=raw_grid.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
                rel=Path('terminal_necromass_samples')/(digest+'.zlib')
                dest=a.out_dir/rel;dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_name(dest.name+f'.{os.getpid()}.tmp')
                with tmp.open('wb') as fout:
                    fout.write(zlib.compress(raw,level=3));fout.flush();os.fsync(fout.fileno())
                os.replace(tmp,dest);syncdir(dest.parent);syncdir(a.out_dir)
                snap=pd.DataFrame({'x':xy[:,0],'y':xy[:,1],'radius':r,'live':live.astype(int),'core_radius':cr,
                                   'center_x':center[0],'center_y':center[1],'grid_relpath':str(rel)})
                for k in KEY+['sim_id','fate','time_step']: snap[k]=row[k]
                snaps.append(snap)
    return pd.DataFrame(rows),base.concat(snaps)


def archive_set(job,a):
    s,meta=job; marker=s/'final_population_results.csv'
    before=stamp(marker)
    if before[0]==0 or time.time()-before[1]/1e9<a.settle_seconds:
        raise ValueError('completion marker not settled')
    f,y,h,inv,obs,metrics=base.load_set_with_metrics(job,a)
    expected=inv['expected_sims']
    if not inv['usable'] or expected<1 or len(f)!=expected or f.sim_id.nunique()!=expected:
        raise ValueError(f'not a complete final set: {inv["issues"]}')
    if set(f.sim_id.astype(int)) != set(range(expected)) or (f.fate=='incomplete').any():
        raise ValueError('missing or incomplete terminal simulations')
    if h.empty or not len(obs) or metrics.empty:
        raise ValueError('missing optimizer history, training observations, or set metrics')
    if y.empty or set(y.sim_id.astype(int)) != set(range(expected)):
        raise ValueError('missing yearly summaries')
    folder=s/'final_sims'; files=[]
    for _,r in f.iterrows():
        sid=int(r.sim_id); terminal=int(r.final_t); yy=y[y.sim_id==sid].sort_values('time_step')
        if terminal<0 or terminal>inv['horizon'] or list(yy.time_step)!=list(range(terminal+1)):
            raise ValueError(f'incomplete yearly trajectory: sim {sid}')
        if yy[['n_alive','n_mechanical','n_alive_all','n_mechanical_all','n_retired','n_total','diameter','diameter_all','n_connected_components','largest_component_fraction']].isna().any().any():
            raise ValueError(f'missing yearly values: sim {sid}')
        if not (yy.n_total==yy.n_mechanical_all+yy.n_retired).all() or not (yy.n_mechanical>=yy.n_alive).all():
            raise ValueError(f'inconsistent yearly counts: sim {sid}')
        end=yy.iloc[-1]
        if any(int(end[k])!=int(r[k]) for k in ['n_alive','n_mechanical','n_alive_all','n_mechanical_all','n_retired']):
            raise ValueError(f'terminal counts inconsistent: sim {sid}')
        p=folder/f'tiller_data_sim_num_{sid}.csv'
        fp=stamp(p); last=last_csv_line(p)
        if int(last['TimeStep'])!=terminal or 'EffectiveFootprintRadius' not in last or 'InMainComponent' not in last:
            raise ValueError(f'truncated or incompatible geometry: {p}')
        files.append([str(p.relative_to(s)),fp,'geometry'])
        gp=folder/f'necromass_grid_sim_{sid}.bin'
        files.append([str(gp.relative_to(s)),stamp(gp),'necromass_grid'])
        log=folder/'sim_logs'/f'sim_{sid}.log'
        if log.is_file(): files.append([str(log.relative_to(s)),stamp(log),'log'])
    pack,snaps=geometry(a,f,y)
    if (f.fate=='alive').any() and (pack.empty or not ((pack.fate=='alive')&pack.terminal).any()):
        raise ValueError('no terminal survivor packing metrics')
    if stamp(marker)!=before or any(stamp(s/rel)!=sig for rel,sig,_ in files):
        raise ValueError('source changed during analysis')
    manifest=dict(meta,set_dir=str(s.resolve()),marker_stamp=json.dumps(before),raw_files=json.dumps(files),n_sims=expected,
                  grid_sidecars=json.dumps(sorted(set(snaps.grid_relpath))) if not snaps.empty else '[]')
    return f,y,h,inv,obs,metrics,pack,snaps,manifest


def archive_worker(job,a):
    try: return archive_set(job,a),None
    except Exception as e: return None,(job[1]['set_key'],repr(e))


def references(a):
    refs=[]
    for kind,provided,name,xlsx in [('harvest',a.harvest,'eriophorum_tiller_count_diameter.csv','all_data.xlsx'),('packing',a.packing_reference,'eriophorum_tiller_packing.csv','figS3.xlsx')]:
        p=provided or next((p for p in [a.input_data/name,a.input_data/xlsx] if p.exists()),None)
        ref=base.reference(p,kind)
        if not ref.empty: refs.append(ref)
    return base.concat(refs)


def stat_tables(y):
    ysets=[];yquestions=[]
    for cohort,frame in [('survivors',y[y.fate=='alive']),('observed',y)]:
        if frame.empty: continue
        ss=fixed_stats(frame,KEY+['time_step'],list(base.TRAJ))
        counts=frame.groupby(KEY+['time_step']).sim_id.nunique().rename('n_sims_observed').reset_index()
        ss=ss.merge(counts,on=KEY+['time_step']);ss['cohort']=cohort;ysets.append(ss)
        qq=fixed_stats(ss,['question','time_step'],[m+'_median' for m in base.TRAJ])
        qq=qq.rename(columns={m+'_median_'+s:m+'_'+s for m in base.TRAJ for s in STATS})
        counts=ss.groupby(['question','time_step']).agg(n_sets_observed=('set_key','nunique'),n_sims_observed=('n_sims_observed','sum')).reset_index()
        qq=qq.merge(counts,on=['question','time_step']);qq['cohort']=cohort;yquestions.append(qq)
    return base.concat(ysets),base.concat(yquestions)


def build_tables(results,a,ref):
    f,y,h=[base.concat([r[i] for r in results]) for i in range(3)]
    sets=base.concat([r[5] for r in results]); pack=base.concat([r[6] for r in results]); snaps=base.concat([r[7] for r in results])
    ys,yq=stat_tables(y)
    # Stable packing columns even if a chunk contains no contacts or no survivors.
    pcols=KEY+['sim_id','fate','time_step','terminal']+list(base.PACK)+['n_mechanical_coord','n_contact_pairs','diameter']
    pack=pack.reindex(columns=pcols)
    terminal=pack[pack.terminal==True]
    p=fixed_stats(terminal[terminal.fate=='alive'],KEY,list(base.PACK))
    sets=sets.merge(p,on=KEY,how='left')
    pp=fixed_stats(terminal,KEY+['fate'],list(base.PACK))
    pq=fixed_stats(pp,['question','fate'],[m+'_median' for m in base.PACK])
    # Different architectures optimize different parameter subsets.
    h=h.reindex(columns=list(dict.fromkeys(PARAMS+HISTORY+['best_loss']+KEY+list(h.columns))))
    training=[]
    for r in results:
        training.append(pd.DataFrame({'set_key':r[8]['set_key'],'question':r[8]['question'],'diameter':r[4]}))
    tables={'parameter_set_metrics_and_scores':sets,'yearly_summary_by_parameter_set':ys,
            'yearly_summary_by_question':yq,'packing_by_simulation_year':pack,'packing_terminal_by_question':pq,
            'empirical_count_residuals_by_set':base.empirical_residuals(f,ref),
            'optimizer_history_all_rows':h,'final_simulation_summaries_compiled':f,
            'terminal_geometry_samples':snaps,'training_diameters':base.concat(training),
            'input_inventory':pd.DataFrame([r[3] for r in results]),
            MANIFEST:pd.DataFrame([r[8] for r in results])}
    if a.compile_yearly: tables['yearly_simulation_summaries_compiled']=y
    return tables


def cleanup(a,manifest):
    if not a.delete_raw or manifest.empty: return
    count=0; freed=0
    for r in manifest.itertuples(index=False):
        s=Path(r.set_dir).resolve()
        if not s.is_relative_to(a.h_dir): raise RuntimeError(f'unsafe archive path {s}')
        marker=s/'final_population_results.csv'
        # Never touch a refitted set or a file whose identity changed after commit.
        if not marker.exists() or stamp(marker)!=json.loads(r.marker_stamp):
            LOG.error('Source changed since archive; not pruning %s',s); continue
        sidecars=[(a.out_dir/rel).resolve() for rel in json.loads(r.grid_sidecars)]
        if any(not p.is_relative_to((a.out_dir/'terminal_necromass_samples').resolve()) or not p.is_file() for p in sidecars):
            LOG.error('Archived grid missing; preserving all raw files for %s',s);continue
        for rel,sig,kind in json.loads(r.raw_files):
            if kind=='log' and not a.delete_logs: continue
            p=s/rel
            if not p.exists(): continue
            if p.is_symlink() or not p.resolve().is_relative_to(s/'final_sims') or stamp(p)!=sig:
                LOG.error('Raw file changed; preserving %s',p); continue
            p.unlink(); count+=1; freed+=sig[0]
    if count: LOG.info('Pruned %d committed raw files; recovered %.2f GiB',count,freed/1024**3)


def ranked(a,sets):
    rows=[]
    for q,g in sets.groupby('question'):
        row={'question':q,'n_sets':len(g),'n_sims':int(g.n_sims.sum()),'n_survivors':int(g.n_survivors.sum()),'accepted_set_fraction':g.passes_gate.mean()}
        for fate in base.FATES: row['prop_'+fate+'_mean']=g['prop_'+fate].mean()
        scores=base.col(g,'comparison_score');row['n_sets_with_diameter_fit']=int(g.diameter_fit_available.sum());row['score_median']=base.median(scores);row['score_q90']=scores.quantile(.9);row['robust_score']=row['score_median']+a.q90_weight*row['score_q90']
        for m in ['diameter_w1_cm','diameter_w1_normalized','best_training_loss','living_density_median','dead_density_median','living_fraction_median','core_void_median','core_multiple_median','radial_growth_100_200_cm_yr','diameter_50_over_200_median','diameter_all_median','n_connected_components_median','largest_component_fraction_median']:
            row[m+'_median_across_sets']=base.median(base.col(g,m))
        rows.append(row)
    summary=pd.DataFrame(rows).sort_values(['accepted_set_fraction','robust_score','question'],ascending=[False,True,True],na_position='last');summary.insert(0,'rank',np.arange(1,len(summary)+1))
    return base.add_pareto(summary)


def read_filtered(a,name,questions):
    p=csvpath(a,name)
    if not p.exists(): return pd.DataFrame()
    pieces=[]
    for chunk in pd.read_csv(p,chunksize=100000):
        z=chunk[chunk.question.isin(questions)]
        if not z.empty: pieces.append(z)
    return base.concat(pieces)


def plot_cumulative(a,summary,sets,ref):
    """Reuse v3 plots. Rank-coded legends and bounded overview pages."""
    order=summary.question.tolist()
    chosen=set(a.questions if a.questions else order[:a.top_n] if a.top_n else order)
    shown=order if a.all_overview_pages else order[:a.overview_n]
    shown=list(dict.fromkeys(shown+[q for q in order if q in chosen]))
    rankmap=dict(zip(summary.question,summary['rank']))
    old_short,old_save,old_pareto=base.short,base.save,base.plot_pareto
    def short(q): return f'R{rankmap[q]:04d}' if q in rankmap else old_short(q)
    def save(fig,path,args):
        # Keep compact rank-only legends, reserve adequate vertical space.
        path.parent.mkdir(parents=True,exist_ok=True)
        if fig.legends:
            for leg in fig.legends:
                for t in leg.get_texts():t.set_fontsize(8)
            fig.tight_layout(rect=(0,.16,1,.95))
        else:fig.tight_layout(rect=(0,0,1,.95))
        fig.savefig(path,dpi=args.plot_dpi,bbox_inches='tight');base.plt.close(fig)
    base.short=short;base.save=save
    try:
        old_pareto(a,summary,a.out_dir/'plots'/'pareto_fate_vs_diameter.png',a.title or a.h_dir.name)
        base.plot_pareto=lambda *args,**kwargs:None
        # Load only plotted questions; archived coordinate histories are never reread.
        qset=set(shown)
        f=read_filtered(a,'final_simulation_summaries_compiled',qset)
        yq=read_filtered(a,'yearly_summary_by_question',qset)
        if not yq.empty:yq=yq[yq.cohort=='survivors']
        pack=read_filtered(a,'packing_by_simulation_year',qset)
        hist=read_filtered(a,'optimizer_history_all_rows',chosen)
        tr=read_filtered(a,'training_diameters',chosen)
        obs_by={k:g.diameter.to_numpy() for k,g in tr.groupby('set_key')} if not tr.empty else {}
        geom=read_filtered(a,'terminal_geometry_samples',chosen)
        snaps=[]
        if not geom.empty and not pack.empty:
            idx={tuple(r[k] for k in KEY+['sim_id','fate','time_step']):r.to_dict() for _,r in pack[pack.terminal==True].iterrows()}
            for keys,g in geom.groupby(KEY+['sim_id','fate','time_step'],sort=False):
                if keys not in idx:raise RuntimeError('archived geometry has no packing row')
                grid=(a.out_dir/str(g.grid_relpath.iloc[0])).resolve()
                if not grid.is_relative_to((a.out_dir/'terminal_necromass_samples').resolve()) or not grid.is_file():
                    raise RuntimeError(f'Missing/invalid archived necromass grid: {grid}')
                center=g[['center_x','center_y']].iloc[0].to_numpy(float)
                snaps.append((idx[keys],(g[['x','y']].to_numpy(),g.radius.to_numpy(),g.live.to_numpy()==1,float(g.core_radius.iloc[0]),center,grid)))
        for i in range(0,len(shown),a.overview_n):
            page=shown[i:i+a.overview_n]; b=copy.copy(a)
            b.questions=[q for q in page if q in chosen] or ['__no_details__']
            b.out_dir=a.out_dir if i==0 else a.out_dir/'overview_pages'/f'page_{i//a.overview_n+1:03d}'
            b.title=(a.title or a.h_dir.name)+f' | cumulative ({len(order)} architectures)'
            select=lambda df:df[df.question.isin(page)] if not df.empty else df
            base.make_plots(b,select(summary),select(sets),select(f),select(yq),select(pack),ref,[x for x in snaps if x[0]['question'] in page],select(hist),obs_by)
    finally:
        base.short=old_short;base.save=old_save;base.plot_pareto=old_pareto


def refresh(a,ref,plots=True):
    sets=readcsv(a,'parameter_set_metrics_and_scores')
    if sets.empty:return
    summary=ranked(a,sets)
    atomic_csv(csvpath(a,'question_model_selection_summary'),summary)
    cols=['rank','question','pareto_eligible','pareto_optimal','pareto_layer','pareto_dominated_by','pareto_exclusion_reason','n_sets','n_sets_with_diameter_fit','n_sims','n_survivors','prop_alive_mean','prop_extinct_mean','prop_overflow_mean','prop_incomplete_mean','diameter_w1_normalized_median_across_sets','robust_score','accepted_set_fraction']
    atomic_csv(csvpath(a,'pareto_h2_candidates'),summary[cols].sort_values(['pareto_layer','rank'],na_position='last'))
    LOG.info('Cumulative archive: %d architectures, %d sets',len(summary),len(sets))
    if plots and not a.skip_plots:plot_cumulative(a,summary,sets,ref)


def settings(a,ref):
    keys=['ecotype','sets_per_question','years','packing_years','packing_sims_per_set','packing_failed_sims_per_set','packing_seed','grid_size','core_fraction','min_alive','max_extinct','max_overflow','weight_diameter','weight_extinct','weight_overflow','missing_diameter_penalty','q90_weight','compile_yearly']
    data={k:getattr(a,k) for k in keys};data['h_dir']=str(a.h_dir)
    data['reference_hash']=hashlib.sha256(ref.to_csv(index=False).encode()).hexdigest()
    data['analyzer_hash']=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
    data['necromass_grid_schema']='NECRO001'
    p=a.out_dir/'archive_settings.json'
    if p.exists() and json.loads(p.read_text())!=data:
        raise RuntimeError('Archive analysis settings/source changed. Use original settings or a new output directory. Raw geometry may already be pruned.')
    if not p.exists():atomic_json(p,data)


def main():
    a=parse();a.out_dir.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    # Lock both the source sweep and destination; do not run two pruning collectors.
    with (a.h_dir/'.incremental.lock').open('a') as source_lock,(a.out_dir/'.lock').open('a') as dest_lock:
        for lock in (source_lock,dest_lock):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        recover(a);ref=references(a);settings(a,ref)
        if not ref.empty:atomic_csv(csvpath(a,'empirical_reference'),ref)
        if a.plots_only:refresh(a,ref);return
        manifest=readcsv(a,MANIFEST);cleanup(a,manifest)
        done=set(manifest.set_key) if not manifest.empty else set()
        doneq=set(manifest.question) if not manifest.empty else set()
        chunks=0; failed={}; last_plot=-1
        # Fork workers only for per-set analysis; only the parent writes archives.
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            while True:
                groups=defaultdict(list)
                for job in base.discover(a):groups[job[1]['question']].append(job)
                ready=[]
                for q,jobs in groups.items():
                    if q in doneq:
                        if any(j[1]['set_key'] not in done for j in jobs):LOG.warning('New set under archived question; ignoring %s (do not refit in place)',q)
                        continue
                    if len(jobs)!=a.sets_per_question:continue
                    markers=[s/'final_population_results.csv' for s,_ in jobs]
                    if not all(p.is_file() for p in markers):continue
                    sig=tuple(tuple(stamp(p)) for p in markers)
                    if any(not v[0] or time.time()-v[1]/1e9<a.settle_seconds for v in sig):continue
                    if failed.get(q)==sig:continue
                    ready.append((q,jobs,sig))
                ready.sort(key=lambda v:(max(x[1] for x in v[2]),v[0]))
                limit=a.sets_per_chunk//a.sets_per_question
                if len(ready)>=limit or (ready and (a.flush or not a.watch)):
                    selected=ready[:limit]; jobs=[j for _,js,_ in selected for j in js]
                    LOG.info('Analyzing %d complete architectures (%d sets)',len(selected),len(jobs))
                    results=list(pool.map(archive_worker,jobs,[a]*len(jobs)))
                    byq=defaultdict(list);bad=set()
                    for job,(r,err) in zip(jobs,results):
                        q=job[1]['question']
                        if err:LOG.error('Preserving unarchived set %s: %s',*err);bad.add(q)
                        else:byq[q].append(r)
                    for q,_,sig in selected:
                        if q in bad:failed[q]=sig
                    valid=[r for q,rs in byq.items() if q not in bad for r in rs]
                    if valid:
                        tables=build_tables(valid,a,ref)
                        append_transaction(a,tables)
                        new=tables[MANIFEST];done.update(new.set_key);doneq.update(new.question)
                        cleanup(a,new);chunks+=1
                        refresh(a,ref,plots=bool(a.plot_every and chunks%a.plot_every==0))
                        if a.plot_every and chunks%a.plot_every==0:last_plot=chunks
                    if a.max_chunks and chunks>=a.max_chunks:break
                    continue
                LOG.info('Archived %d sets; %d additional complete architectures ready; %d blocked questions',len(done),len(ready),len(failed))
                if not a.watch:break
                time.sleep(a.poll_seconds)
        if chunks!=last_plot:refresh(a,ref)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:LOG.info('Stopped. Committed data retained; any interrupted append rolls back on restart.')
