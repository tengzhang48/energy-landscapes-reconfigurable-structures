"""Collects the numbers quoted in the README from results/*.json into results/summary.json."""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def load(name):
    return json.loads((R / name).read_text())


c = load("step0_control.json")
out = dict(control=dict(fold_deg=c["fold_deg"], max_grad_all_dofs=max(r["g_all_dofs"] for k in ("A", "fold") for r in c[k]),
                        index_changes=c["fold_index_changes"]))
m = load("step1_mesh.json")
out["mesh"] = {k: v["summary"] for k, v in m.items()}
for W in (100, 200):
    s = load(f"step3_fold_W{W}.json")
    out[f"shell_W{W}"] = dict(fold_deg=s["fold_deg"], critical_irrep=s["at_fold"]["lowest"]["irrep"],
                              parities=s["at_fold"]["mode_parities"],
                              eig_at_fold=s["at_fold"]["eig"],
                              overlap_with_tangent=s["at_fold"]["overlap_mode_with_branch_tangent"],
                              Fphi_projection=s["at_fold"]["Fphi_projection_lowest_mode"],
                              Fphi_other_classes=s["at_fold"]["Fphi_projection_other_modes"],
                              lambda_exponent=s["fit"]["lambda_exponent"],
                              lambda2_zero_deg=s["fit"]["lambda2_linear_zero_deg"],
                              barrier_exponent=s["fit"]["barrier_exponent"],
                              barrier23_zero_deg=s["fit"]["barrier23_linear_zero_deg"])
    d = load(f"shell_symmetric_W{W}.json") if (R / f"shell_symmetric_W{W}.json").exists() else []
    out[f"shell_W{W}"]["eight_fold_saddle_eigenvalue"] = {r["phi"]: r["eig"]["A1 (invariant)"][0] for r in d}
n4 = load("step4_nw4.json")
out["shell_W100_nw4"] = dict(fold_deg=n4["fold_deg"], critical_irrep=n4["at_fold"]["lowest"]["irrep"],
                             parities=n4["at_fold"]["mode_parities"], eig_at_fold=n4["at_fold"]["eig"])
if (R / "step4_w400.json").exists():
    w4 = load("step4_w400.json")
    out["shell_W400"] = dict(fold_deg=w4["fold_deg"], group=w4["group"], g_fold=w4["g_fold"])
else:
    out["shell_W400"] = "not converged"
out["rod"] = {}
for mm in (16, 32, 64):
    p, a = load(f"rod_pitchfork_m{mm}.json"), load(f"rod_above110_m{mm}.json")
    out["rod"][f"m{mm}"] = dict(eight_fold_crossings_deg=p["crossings"], fold_deg=a["fold"]["phi"], fold_E=a["fold"]["E"],
                                fold_low_eig=a["fold"]["low"], branches=p["branches"])
out["rod"]["vs_paper_fig_S4"] = dict(at_80_deg=load("rod_check_80deg.json"), dashed=load("rod_dashed_m16.json"))
(R / "summary.json").write_text(json.dumps(out, indent=1))
print("written", R / "summary.json", "; rod folds", [round(out["rod"][f"m{m}"]["fold_deg"], 4) for m in (16, 32, 64)])
