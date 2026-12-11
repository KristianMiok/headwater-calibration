"""Build the anonymised review archive (headwater-calibration-anon.zip).

Run from the repository root:  python3 scripts/build_anon_archive.py

Standard library only. Takes the files listed below from the working tree, uses
anon_deposit/README.md and anon_deposit/LICENSE in place of the repository ones,
strips the author block from pyproject.toml, and refuses to write the archive if
any text file in it still contains an identifying string.
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_EE_2026-12" / "headwater-calibration-anon.zip"
TOP = "headwater-calibration-anon"

FOCAL = ["Astacus_astacus", "Austropotamobius_torrentium_pooled",
         "Faxonius_limosus_alien", "Pacifastacus_leniusculus_alien"]
NON_FOCAL = ["Austropotamobius_fulcisianus_pooled", "Pontastacus_leptodactylus_pooled",
             "Procambarus_clarkii_alien", "Procambarus_clarkii_native"]

SCRIPTS = ["01_pilot_synthetic.py", "export_map_layer.py", "make_figures_dd.py",
           "protocol_b_headwater_analysis.py", "reproduce_tables.py",
           "robustness_density_control.py", "repair_master_table.py",
           "final_v1/panel_tables.py", "final_v1/record_class_tables.py", "final_v1/segment_classes.py",
           "final_v1/methods_numbers.py",
           "final_v1/local_only_analysis.py", "final_v1/extract_local_only.py"]
TABLES = ["panel_mondrian.csv", "panel_mondrian_xgboost.csv",
          "record_class_composition.csv", "record_class_coverage.csv", "record_class_gap_bootstrap.csv",
          "record_class_distance_to_pool.csv", "figure4_basin_coverage.csv", "figureS2_counts.csv",
          "protocol_b_headwater.csv", "robustness_density_control.csv",
          "map_layer_Austropotamobius_torrentium_pooled_random_forest_L20.csv",
          "map_layer_Pacifastacus_leniusculus_alien_random_forest_L20.csv",
          "figure2_bias_summary_DD.csv", "figureS1_within_group_correlations_DD.csv",
          "reproduced_panel.csv", "reproduced_table_S1.csv", "sensitivity_headwater_rule.csv",
          "synthetic_binned.csv", "synthetic_correlations.csv",
          "methods_numbers.csv", "no_high_share.csv", "tk25_grid_shares.csv",
          "local_only_panel.csv", "local_only_record_class.csv", "local_only_gap_bootstrap.csv",
          "local_only_info.csv", "local_only_analysis_output.txt"]
FIGURES = ["results/figures_DD/Fig_1.png", "results/figures_DD/Fig_2.png",
           "results/figures_DD/Fig_3.png", "results/figures_DD/Fig_S1.png",
           "results/figures/synthetic_pilot.png"]

IDENTIFYING = re.compile(
    r"miok|kristian|p[aâ]rvulescu|lucian|laza|robnik|[sš]krlj|ljubljana|timi[sșş]oara|"
    r"uvt\.ro|uni-lj|ijs\.si|github\.com|/Users/|Desktop|trustworthy.sdm|crayfish\.ro", re.I)
TEXT_SUFFIXES = {".py", ".md", ".toml", ".csv", ".txt", ".cfg", ".lock", ""}


def anonymise_pyproject(text: str) -> str:
    text = re.sub(r'^name = ".*"$', 'name = "headwater-calibration"', text, count=1, flags=re.M)
    text = re.sub(r"^authors = \[\n(?:.*\n)*?\]\n", "", text, count=1, flags=re.M)
    text = re.sub(r"^\[project\.urls\]\n(?:(?!\[).*\n)*", "", text, flags=re.M)
    return text


def anonymise_source(text: str) -> str:
    # The companion project is named in comments and docstrings only.
    return text.replace("trustworthy-sdm", "companion-project")


members: list[tuple[str, bytes]] = []
missing: list[str] = []


def add(rel: str, data: bytes | None = None, src: Path | None = None) -> None:
    path = src if src is not None else ROOT / rel
    if data is None:
        if not path.is_file():
            missing.append(rel)
            return
        data = path.read_bytes()
    members.append((rel, data))


add("README.md", src=ROOT / "anon_deposit" / "README.md")
add("LICENSE", src=ROOT / "anon_deposit" / "LICENSE")
add("pyproject.toml", anonymise_pyproject((ROOT / "pyproject.toml").read_text(encoding="utf-8")).encode())
for rel in (".gitignore", "conftest.py", "uv.lock", "data/processed/.gitkeep"):
    add(rel)
for p in sorted((ROOT / "src" / "sdm_geometry").glob("*.py")):
    add(f"src/sdm_geometry/{p.name}", anonymise_source(p.read_text(encoding="utf-8")).encode())
for p in sorted((ROOT / "tests").glob("*.py")):
    add(f"tests/{p.name}")
for name in SCRIPTS:
    add(f"scripts/{name}")
for name in TABLES:
    add(f"results/tables/{name}")
for rel in FIGURES:
    add(rel)
for entity in FOCAL:
    add(f"data/raw/{entity}/predictors.parquet")
    add(f"data/raw/{entity}/segment_record_class.csv")
    for algo in ("random_forest", "xgboost"):
        add(f"data/raw/{entity}/benchmark_{algo}_combined.npy")
        for level in (3, 10, 20):
            add(f"data/raw/{entity}/replicates_{algo}_combined_L{level}.npy")
        add(f"data/raw/{entity}/benchmark_{algo}_local_only.npy")
        for level in (3, 10, 20):
            add(f"data/raw/{entity}/replicates_{algo}_local_only_L{level}.npy")
    add(f"data/raw/{entity}/local_only_predictors.txt")
for entity in NON_FOCAL:
    add(f"data/raw/{entity}/predictors.parquet")
    add(f"data/raw/{entity}/benchmark_random_forest_combined.npy")
    for level in (20, 10):   # a unit whose low-accuracy pool is too small for 20% is reported at 10%
        if (ROOT / "data" / "raw" / entity / f"replicates_random_forest_combined_L{level}.npy").exists():
            add(f"data/raw/{entity}/replicates_random_forest_combined_L{level}.npy"); break
for p in sorted((ROOT / "data" / "replicate_surfaces_protocol_b").rglob("*.parquet")):
    add(str(p.relative_to(ROOT)))

if missing:
    sys.exit("Missing files, archive not written:\n  " + "\n  ".join(missing))

problems = []
for rel, data in members:
    suffix = Path(rel).suffix
    if suffix in TEXT_SUFFIXES or Path(rel).name in {"LICENSE", ".gitignore"}:
        text = data.decode("utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            if IDENTIFYING.search(line):
                problems.append(f"{rel}:{i}: {line.strip()[:120]}")
        if suffix == ".py":
            compile(text, rel, "exec")
if problems:
    sys.exit("Identifying strings found, archive not written:\n  " + "\n  ".join(problems[:40]))

OUT.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for rel, data in members:
        info = zipfile.ZipInfo(f"{TOP}/{rel}", date_time=(2026, 12, 11, 12, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        z.writestr(info, data)

total = sum(len(d) for _, d in members)
print(f"{len(members)} files, {total / 1e6:.1f} MB uncompressed, {OUT.stat().st_size / 1e6:.1f} MB zipped")
print(f"Wrote {OUT}")
