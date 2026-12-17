"""At equal inference cost, does a chunked model on a fine grid beat a one-step model on a coarser grid (1D)?

A grid's floor is the error of the true solution sampled to that grid, the best any model on it can score.
Comparisons where the one-step coarse model is already within HEADROOM x its floor are decided by the grid,
not by chunking, so they are reported separately. Reads experiments/ks_frontier/results/frontier_1d.json.

  python experiments/inference_cost/equal_cost_1d.py"""
import json

BANDS = ("32", "48", "64", "96", "128")
HEADROOM = 2.0                      # a cell needs error >= 2x its own floor to count as not floor-limited


def front(rows):
    """Pareto-minimal rows on (ms, err); rows are dicts."""
    out = []
    for r in rows:
        if not any(q["ms"] <= r["ms"] and q["err"] <= r["err"] and q is not r and
                   (q["ms"], q["err"]) != (r["ms"], r["err"]) for q in rows):
            out.append(r)
    return sorted(out, key=lambda r: r["ms"])


def main():
    d = json.load(open("experiments/ks_frontier/results/frontier_1d.json"))
    floors = d["_floors"]
    cells = {k: v for k, v in d.items() if not k.startswith("_")}
    out = {}

    for B in BANDS:
        rows = []
        for k, v in cells.items():
            b = v["bands"].get(B)
            if not b:
                continue
            f = floors.get(f'{v["res"]}_{B}')
            rows.append(dict(cell=k, res=v["res"], c=v["c"], w=v["width"], ms=v["frame_ms"],
                             err=b["end"], floor=f, head=(b["end"] / f if f else None)))
        if not rows:
            continue
        # which grids can even be measured at this band: at least one cell clear of its floor
        grids_kept = sorted({r["res"] for r in rows
                             if r["head"] is not None and r["head"] >= HEADROOM})
        sat = [r["cell"] for r in rows if r["head"] is not None and r["head"] < HEADROOM and r["res"] in grids_kept]
        print(f"\n===== comparison band {B} =====")
        print(f"  {len(rows)} cells have a band-{B} number; grids with any headroom at this band: {grids_kept or 'none'}")
        if sat:
            print(f"  saturating (within {HEADROOM}x of the floor, kept but flagged): {', '.join(sat)}")

        # cheapest one-step model on a coarser grid vs chunked models at no more cost
        posed = []
        for o in [r for r in rows if r["c"] == 1]:
            rivals = [r for r in rows if r["c"] > 1 and r["res"] > o["res"] and r["ms"] <= o["ms"]]
            if not rivals:
                continue
            best = min(rivals, key=lambda r: r["err"])
            posed.append(dict(one_step=o["cell"], one_ms=o["ms"], one_err=o["err"],
                              chunked=best["cell"], ch_ms=best["ms"], ch_err=best["err"],
                              ratio=o["err"] / best["err"],
                              floor_decided=o["head"] is not None and o["head"] < HEADROOM))
        if posed:
            print("  posed question, one-step on a coarser grid vs the best chunked cell at no more cost:")
            for p in sorted(posed, key=lambda p: -p["ratio"])[:6]:
                tag = "  <- settled by the coarse grid's floor, not by chunking" if p["floor_decided"] else ""
                print(f"    {p['one_step']:14s} {p['one_ms']:6.3f} ms {p['one_err']:9.4g}  vs  "
                      f"{p['chunked']:14s} {p['ch_ms']:6.3f} ms {p['ch_err']:9.4g}   "
                      f"chunked better {p['ratio']:7.1f}x{tag}")
            nfd = [p for p in posed if not p["floor_decided"]]
            print(f"    {len(posed)} pairs, {len(posed) - len(nfd)} of them settled by the floor, {len(nfd)} not")

        # within-grid comparison, for grids clear of their floor
        per_grid = {}
        for res in grids_kept:
            g = [r for r in rows if r["res"] == res]            # no headroom filter inside a grid
            fr = front(g)
            ones = [r for r in g if r["c"] == 1]
            on_front = [r["cell"] for r in fr if r["c"] == 1]
            dom = []
            for o in ones:
                better = [r for r in g if r["ms"] <= o["ms"] and r["err"] < o["err"]]
                if better:
                    b = min(better, key=lambda r: r["err"])
                    dom.append(dict(one_step=o["cell"], one_ms=o["ms"], one_err=o["err"], by=b["cell"],
                                    by_ms=b["ms"], by_err=b["err"]))
            per_grid[res] = dict(front=[r["cell"] for r in fr], front_c=[r["c"] for r in fr],
                                 one_step_on_front=on_front, one_step_dominated=dom,
                                 saturating=[r["cell"] for r in g if r["head"] and r["head"] < HEADROOM])
            print(f"  grid {res}, all cells: front is "
                  f"{', '.join(f'{r['cell']}(c{r['c']})' for r in fr)}")
            print(f"    one-step cells on the front: {on_front or 'NONE'}")
            for x in dom:
                print(f"    {x['one_step']:14s} {x['one_ms']:6.3f} ms {x['one_err']:9.4g}  dominated by  "
                      f"{x['by']:14s} {x['by_ms']:6.3f} ms {x['by_err']:9.4g}")
        out[B] = dict(n_cells=len(rows), grids_cleared=grids_kept, saturating=sat,
                      posed=posed, per_grid={str(k): v for k, v in per_grid.items()})
    json.dump(out, open("experiments/inference_cost/results/equal_cost_1d.json", "w"), indent=1)
    print("\nsaved experiments/inference_cost/results/equal_cost_1d.json")


if __name__ == "__main__":
    main()
