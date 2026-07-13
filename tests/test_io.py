import json
from pathlib import Path

from couette.io import (
    build_metadata,
    config_digest,
    load_yaml,
    prepare_run_directory,
    write_csv,
)


def test_config_digest_is_order_independent() -> None:
    assert config_digest({"a": 1, "b": 2}) == config_digest({"b": 2, "a": 1})


def test_different_configs_receive_different_directories(tmp_path: Path) -> None:
    first = prepare_run_directory(tmp_path, "lift_up", {"nu": 0.1})
    second = prepare_run_directory(tmp_path, "lift_up", {"nu": 0.2})
    assert first != second
    assert json.loads((first / "config.json").read_text(encoding="utf-8")) == {
        "nu": 0.1
    }


def test_load_yaml_requires_a_mapping(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    try:
        load_yaml(path)
    except ValueError as error:
        assert "mapping" in str(error)
    else:
        raise AssertionError("list-valued YAML should be rejected")


def test_metadata_records_source_and_worktree_state() -> None:
    metadata = build_metadata(Path.cwd(), {"nu": 0.1}, invocation=["test"])
    assert len(metadata["source_tree_sha256"]) == 64
    assert isinstance(metadata["git_worktree_dirty"], bool)


def test_prepare_run_directory_rejects_source_mismatch(tmp_path: Path) -> None:
    directory = prepare_run_directory(
        tmp_path,
        "lift_up",
        {"nu": 0.1},
        source_tree_sha256="a" * 64,
    )
    (directory / "metadata.json").write_text(
        json.dumps({"source_tree_sha256": "a" * 64}),
        encoding="utf-8",
    )

    same = prepare_run_directory(
        tmp_path,
        "lift_up",
        {"nu": 0.1},
        source_tree_sha256="a" * 64,
    )
    assert same == directory

    try:
        prepare_run_directory(
            tmp_path,
            "lift_up",
            {"nu": 0.1},
            source_tree_sha256="b" * 64,
        )
    except RuntimeError as error:
        assert "source tree differs" in str(error)
    else:
        raise AssertionError("source-mismatched result reuse should be rejected")


def test_write_csv_uses_repository_newlines(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    write_csv(path, [{"a": 1, "b": 2}], ("a", "b"))
    assert path.read_bytes() == b"a,b\n1,2\n"
