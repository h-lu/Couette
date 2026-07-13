from pathlib import Path


def test_required_research_documents_exist() -> None:
    paths = [
        "README.md",
        "docs/problem/conjecture.md",
        "docs/problem/notation.md",
        "docs/theory/lift-up.md",
        "docs/theory/enhanced-dissipation.md",
        "docs/theory/weak-excursion-threshold.md",
        "docs/roadmap/research-stages.md",
        "docs/roadmap/stage-2-frozen-streak-interface.md",
        "docs/roadmap/stage-2-nonmodal-interface.md",
        "docs/roadmap/stage-3-time-ordered-interface.md",
        "docs/literature/evidence-matrix.md",
        "docs/research-log/README.md",
        "assets/math_papers/wei_zhang_2021/paper_asset_pack.yaml",
        "assets/math_papers/wei_zhang_2021/theorem_assets/theorem_1_1.yaml",
        "configs/nonmodal_streak.yaml",
        "configs/rnl_finite_time_optimization.yaml",
        "configs/rnl_finite_time_total_optimization.yaml",
        "configs/rnl_scout_finite_time.yaml",
        "configs/rnl_scout_finite_time_refined.yaml",
        "configs/rnl_scout_finite_time_total.yaml",
        "configs/rnl_scout_finite_time_total_refined.yaml",
        "configs/rnl_seed_optimization.yaml",
        "configs/rnl_scout_optimized.yaml",
        "configs/time_ordered_streak.yaml",
        "references/references.bib",
        "CITATION.cff",
        "LICENSE",
    ]
    assert all(Path(path).is_file() for path in paths)


def test_docs_contain_evidence_labels_and_no_unfinished_markers() -> None:
    text = "\n".join(
        path.read_text(encoding="utf-8") for path in Path("docs").rglob("*.md")
    )
    for label in ("已证明事实", "可直接推论", "数值证据", "工作猜想"):
        assert label in text
    forbidden = ("T" + "ODO", "T" + "BD", "F" + "IXME")
    assert not any(marker in text for marker in forbidden)


def test_readme_documents_reproduction_commands() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    for command in (
        "couette lift-up",
        "couette enhanced-dissipation",
        "couette frozen-streak",
        "couette nonmodal-streak",
        "couette rnl-seed-optimize",
        "couette time-ordered-streak",
        "couette reproduce --all",
    ):
        assert command in readme
