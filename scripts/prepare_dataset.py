"""
CLI Entrypoint: Audit raw HIT-UAV dataset, build engineered 4-class dataset
with annular thermal DontCare masking & rare-class Copy-Paste, and generate EDA charts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_uav.data_pipeline import build_clean_thermal_dataset
from thermal_uav.eda_plots import generate_eda_dashboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare defense-grade 4-class HIT-UAV thermal dataset.")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "iha-dataset" / "hit-uav")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "datasets" / "hit_uav_4cls")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "assets")
    parser.add_argument("--oversample-factor", type=int, default=4)
    args = parser.parse_args()

    print(f"[1/2] Building engineered 4-class LWIR dataset -> {args.out_dir}")
    summary = build_clean_thermal_dataset(
        raw_root=args.raw_dir,
        output_root=args.out_dir,
        oversample_rare_factor=args.oversample_factor,
    )
    print(json.dumps(summary, indent=2))

    print(f"[2/2] Rendering telemetry & target signature EDA dashboard -> {args.assets_dir}")
    chart_path = generate_eda_dashboard(args.raw_dir, args.out_dir, args.assets_dir)
    print(f"Saved EDA dashboard: {chart_path}")


if __name__ == "__main__":
    main()
