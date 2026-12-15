"""Read-only Phase 2.5. Python 3.9+, NumPy. Run from the Ulysses repository root."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

LAYERS = (0, 8, 16, 24, 32)
K, T, H, W = 24, 2048, 16384, 356
NAMES = ("lin", "curve", "lin+on", "curve+on", "state", "carry")
def check(ok, why):
    if not ok:
        raise ValueError(why)

def records(root, name):
    with (root / (name + ".jsonl")).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def private(h):
    # No segment padding. L0 exports an even number of rows, L1 sends its excess to the shared tier.
    parents = np.maximum(0, (h - W + 1) // 2)
    return h - 2 * parents + np.minimum(parents, W), parents, np.maximum(0, parents - W)

def load(root):
    meta = json.loads((root / "boundaries.json").read_text())
    cfg = meta["configs"]["B"]
    seqs = meta["sequences"]
    check(meta["phase"] == 2 and meta["flush_tokens"] == T and len(seqs) == 8 and
          [s["order"] for s in seqs[:4]] == ["AA","AB","BB","BA"] and
          all(s["arm"] == "B" and s["seq"] == i and s["boundaries"] == [H] for i,s in enumerate(seqs[:4])),
          "wrong reference or B sequence order")
    check(cfg["log_kv_cluster_k_max"] == K and cfg["log_kv_B_prime"] == 370 and
          cfg["log_kv_copy_pool_tokens"] == 1024 and cfg["log_kv_shared_tier"] and
          cfg["log_kv_budget_mode"] == "direct_int8" and not cfg.get("log_kv_alpha_exact_tokens") and
          cfg.get("log_kv_seg_gap_max") is None and not cfg["log_kv_semantic_seed_stop"] and
          meta["config_overrides"]["block_size"] == 33792, "requires Phase 2 unsegmented K24/P1024")
    check(list(records(root,"prompts")) == [dict(tokens=2*H,sha256=s["sha256"]) for s in seqs],
          "prompt mismatch")
    events, ladders, seen = {}, {}, defaultdict(int)
    for r in records(root,"dispatch"):
        l = r["layer"]
        i,f = divmod(seen[l],15)
        seen[l] += 1
        if i >= 4 or l not in LAYERS:
            continue
        check(r["start"] == f*T and r["active_after"] == [[K]*8] and len(r["loads"]) == 8, "bad dispatch")
        if i%2 and f < 8:
            check(events[i-1,l,f]["assignment_sha256"] == r["assignment_sha256"], "prefix ID mismatch")
        events[i,l,f] = r
    check(dict(seen) == {l:120 for l in range(36)}, "incomplete dispatch")
    for r in records(root,"shadow"):
        if r["seq"] >= 4:
            continue
        k = tuple(r[x] for x in ("seq","layer","g","flush"))
        check(k not in ladders and r["match"] and r["mass"] == T*(k[-1]+1)
              and r["prefix_mass"] == min(H,r["mass"]), "bad ladder row")
        ladders[k] = r
    check(len(ladders)==2400, "incomplete B ladder")
    data = {}
    for i in range(4):
        for l in LAYERS:
            for g in range(8):
                loads = [events[i,l,f]["loads"][g] for f in range(15)]
                x, sh, direct = [np.array([a[k] for a in loads]) for k in ("counts","shadow_counts","direct")]
                check(x.shape == sh.shape == (15,K) and (x.sum(1)==T).all() and (sh.sum(1)==T).all()
                      and np.all(sh>=direct) and np.all(x>=direct) and (x[0]>0).all(), "load mismatch")
                r = [ladders[i,l,g,f] for f in range(15)]
                occ, _, spill = private(x.cumsum(0))
                check(np.array_equal(occ.sum(1), [a["private"] for a in r]) and
                      np.array_equal(np.minimum(spill.sum(1), K*W), [a["shared"] for a in r]),
                      f"occupancy replay failed {i,l,g}")
                for q in "vk":
                    key = "prefix_"+q
                    check(all(np.isclose(sum(a[key+"_by_cluster"]),a[key],rtol=1e-8,atol=1e-8)
                              and np.isclose(a[key+"_energy"],r[7][key+"_energy"],rtol=1e-8,atol=0)
                              for a in r[7:]) and r[7][key+"_energy"]>0, "prefix energy or SSE mismatch")
                data[i,l,g] = x,sh,r
    return data

def slope(x, y, w):
    xc = x - np.average(x, weights=w)
    den = np.dot(w,xc*xc)
    return np.dot(w*xc,y)/den if den>1e-16 else np.nan

def features(x,h):
    occ, before, _ = private(h)
    added = private(h+x)[1] - before
    q = x*x/(x+h)
    on = (x>0).astype(float)
    return [np.column_stack(z) for z in ((x,), (q,), (x,on), (q,on),
            (q,on,x*np.log(h/(H/K)),x*occ/(2*W)), (added,on))]

def lane(data,i,l,g,d,q):
    a, _, ra = data[i-1,l,g]
    b, sh, rb = data[i,l,g]
    end = 8+d
    h = a[:8].sum(0)
    key = "prefix_"+q
    energy = ra[7][key+"_energy"]
    check(np.array_equal(a[:8],b[:8]) and ra[7][key+"_by_cluster"] == rb[7][key+"_by_cluster"]
          and np.isclose(energy,rb[7][key+"_energy"],rtol=1e-8), "unmatched pre-switch state")
    ctrl,sw = (x[8:end+1].sum(0) for x in (a,b))
    x = 100*(sw-ctrl)/sw.sum()
    # Each y is a contribution to lane NMSE in ppm. Per-member slopes use y * H / h.
    y = (np.array(rb[end][key+"_by_cluster"]) - ra[end][key+"_by_cluster"])*1e6/energy
    per = y*H/h
    def merges(rows,kind):
        return np.sum([r["merges"][kind+"_prefix"] for r in rows[8:end+1]],axis=0)
    beta,tier = [(merges(rb,t)-merges(ra,t))/h for t in ("beta","tier")]
    top = int(np.argmax(sw))
    rem = np.arange(K)!=top
    pos = y.clip(min=0).sum()
    out = dict(l=l,g=g,slope=slope(x,per,h),drop=slope(x[rem],per[rem],h[rem]),
               beta=slope(x,beta,h),via=slope(beta,per,h),tier=slope(x,tier,h),
               top=max(y[top],0)/pos if pos>0 else np.nan,
               tot=y.sum(),idle=y[sw==0].sum(),nidle=int((sw==0).sum()))
    if d==0:
        alt = sh[8]
        wake = (sw==0)&(alt>0)
        swf = features(sw,h)
        def traffic(z):
            # Actual private output rows and tier admissions, not historical merge counts.
            _,parents,spill=private(h+z)
            _,prev,old=private(h)
            return np.array([(parents-prev).sum(),(spill-old).sum(),max(0,int(spill.sum())-K*W)
                             -max(0,int(old.sum())-K*W)])
        out.update(y=y,sw=sw,alt=alt,wake=wake,traffic=np.stack([traffic(sw),traffic(alt)]),
                   fit=[s-c for s,c in zip(swf,features(ctrl,h))],
                   delta=[v-s for v,s in zip(features(alt,h),swf)])
    return out

def fmt(x):
    return f"{x:+.4g}" if np.isfinite(x) else "NA"

def stats(rows,k):
    z = np.array([a[k] for a in rows])
    z = z[np.isfinite(z)]
    return (np.median(z) if len(z) else np.nan, int((z>0).sum()), len(z))

def sign(rows,k):
    m,p,n = stats(rows,k)
    return f"{p}/{n}" if n else "NA"

def summarize(rows,label):
    main = [a for a in rows if a["l"]]
    z = np.array([a["slope"] for a in main if np.isfinite(a["slope"])])
    qs = np.percentile(z,[25,50,75]) if len(z) else [np.nan]*3
    med = [stats([a for a in rows if a["l"]==l],"slope")[0] for l in LAYERS]
    top = stats(main,"top")[0]
    print(label, "/".join(map(fmt,qs)),sign(main,"slope")," ".join(map(fmt,med)),
          "|",*(sign(main,k) for k in ("beta","via","tier")), "|",fmt(top),sign(main,"drop"),
          "|",fmt(np.mean([a["tot"] for a in main])),fmt(np.mean([a["idle"] for a in main])))

def plugin(rows,label):
    # Within layer, train on seven groups. Hold out all clusters of the eighth group.
    # Fit paired differences of TOTAL cluster error, not per-member error.
    main = [r for r in rows if r["l"]]
    errors = np.full((len(main),len(NAMES)),np.nan)
    effects = errors.copy()
    waking = errors.copy()
    bucket = np.full((len(main),len(NAMES),3),np.nan)
    outside = 0
    for j,r in enumerate(main):
        train = [s for s in main if s["l"]==r["l"] and s["g"]!=r["g"]]
        loads = np.concatenate([s["sw"] for s in train])
        outside += np.count_nonzero((r["alt"]<loads.min())|(r["alt"]>loads.max()))
        Y = np.concatenate([s["y"] for s in train])
        for m in range(len(NAMES)):
            X = np.vstack([s["fit"][m] for s in train])
            coef,_,rank,_ = np.linalg.lstsq(X,Y,rcond=None)
            if rank < X.shape[1]:
                continue
            residual = np.abs(r["y"]-r["fit"][m]@coef)
            errors[j,m] = residual.sum()
            top = np.arange(K)==np.argmax(r["sw"])
            for k,mask in enumerate((r["sw"]==0,top,(r["sw"]>0)&~top)):
                bucket[j,m,k] = residual[mask].sum()
            change = r["delta"][m]@coef
            effects[j,m] = change.sum()
            waking[j,m] = change[r["wake"]].sum()
    valid = np.isfinite(effects[:,0])
    check(np.allclose(effects[valid,0],0,atol=1e-6), "linear conservation failed")
    base = np.array([np.abs(r["y"]).sum() for r in main])
    print(label,"zero->fed",sum(int(r["wake"].sum()) for r in main),"/",
          sum(r["nidle"] for r in main),"outside",outside,"/",len(main)*K)
    if label.endswith("V"):
        traffic=np.sum([r["traffic"] for r in main],axis=0)
        print("  counts actual->shadow, private output / tier inserts / tier merges (all members):",
              " -> ".join("/".join(map(str,row)) for row in traffic))
    for m,name in enumerate(NAMES):
        ok = valid & np.isfinite(errors[:,m])
        if not ok.any():
            print(name,"NA")
            continue
        def ratio(den):
            return fmt(errors[ok,m].sum()/den.sum()) if den.sum()>0 else "NA"
        e = effects[ok,m]
        lay = []
        for l in LAYERS[1:]:
            idx = ok & np.array([r["l"]==l for r in main])
            lay.append(fmt(effects[idx,m].mean()) if idx.sum()==8 else "NA")
        bm = bucket[ok,m].sum(0)
        bl = bucket[ok,0].sum(0)
        rel = "/".join(fmt(v/w) if w>0 else "NA" for v,w in zip(bm,bl))
        print(f"{name:9} {ok.sum():2}",ratio(base[ok]),ratio(errors[ok,0]),rel,
              "|",fmt(e.mean()) if m else "0",fmt(waking[ok,m].mean()),
              int((e < -1e-9).sum()),"|"," ".join(lay) if m else "0 0 0 0")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,nargs="?",default=Path("out/gate_be32k_pair1_8gpu"))
    data=load(parser.parse_args().root)
    print("OK B: 4 prompts, 2400 ladder rows, occupancy replay, matched prefixes. Units: NMSE x 1e6.")
    print("dir d K/V | slope IQR(low/median/high) per pp, +/valid, med L0 8 16 24 32 | +/valid load->Beta Beta->error load->tier | median top1+ share, +/valid w/o top1 | actual idle")
    for i,direction in [(1,"AB"),(3,"BA")]:
        for d in (0,6):
            for q in "vk":
                rows=[lane(data,i,l,g,d,q) for l in LAYERS for g in range(8)]
                summarize(rows,f"{direction} {d} {q.upper()}")
    print("d0 | model n held-out L1/null L1/lin vs.lin(idle/top1/rest) | shadow-actual incl.wake, wake, nBetter | L8 16 24 32")
    for i,direction in [(1,"AB"),(3,"BA")]:
        for q in "vk":
            plugin([lane(data,i,l,g,0,q) for l in LAYERS for g in range(8)],direction+" "+q.upper())

if __name__=="__main__":
    main()
