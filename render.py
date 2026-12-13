"""Single entry point for the whole presentation pipeline.

    uv run python render.py [check|figs|anims|deck|preview|all]

``all`` regenerates figures, animations, validates the contract, assembles the
PPTX and exports the PDF/PNG proof sheets. Run with the project environment
created by ``uv sync``; never pip.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def run(script: Path) -> None:
    print(f"==> {script.relative_to(ROOT)}")
    subprocess.run([sys.executable, str(script)], check=True, cwd=ROOT)


def check() -> None:
    print("==> scripts/check-dashes.sh")
    # The gate's documented scope is the 14 slides plus RULES.md and README.md.
    # Passing explicit files avoids scanning the French source-of-truth docs
    # (FILM_NARRATIF.md, DECK_CONTRACT.md), whose prose legitimately uses
    # typographic dashes and is not on-screen content.
    prose = sorted((ROOT / "slides").glob("*.md")) + [ROOT / "RULES.md", ROOT / "README.md"]
    subprocess.run(
        ["sh", str(SCRIPTS / "check-dashes.sh"), *[str(p.relative_to(ROOT)) for p in prose]],
        check=True,
        cwd=ROOT,
    )
    run(SCRIPTS / "check_keys.py")


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode not in {"check", "figs", "anims", "deck", "preview", "all"}:
        raise SystemExit(f"unknown mode {mode!r}; use check|figs|anims|deck|preview|all")
    if mode in ("figs", "all"):
        run(SCRIPTS / "figures" / "transformers_figs.py")
        run(SCRIPTS / "figures" / "s02_qkv_figs.py")
        run(SCRIPTS / "figures" / "s03_mask_scale_figs.py")
        run(SCRIPTS / "figures" / "s04_mha_pe_figs.py")
        run(SCRIPTS / "figures" / "s05_block_lm_figs.py")
        run(SCRIPTS / "figures" / "s06_transfer_figs.py")
    if mode in ("anims", "all"):
        pass  # v3: no video, no MP4, no animations to render
    if mode in ("check", "all"):
        check()
    if mode in ("deck", "all"):
        run(SCRIPTS / "deck.py")
    if mode in ("preview", "all"):
        run(SCRIPTS / "preview.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
