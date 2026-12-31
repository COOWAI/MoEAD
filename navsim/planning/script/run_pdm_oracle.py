"""Dedicated entrypoint for six-candidate, per-scene NAVSIM oracle diagnostics."""
import os

os.environ["DD_PDM_ORACLE_DIAGNOSTIC"] = "1"

from navsim.planning.script.run_pdm_score import main


if __name__ == "__main__":
    main()
