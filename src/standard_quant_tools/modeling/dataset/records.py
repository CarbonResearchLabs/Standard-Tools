"""
Verified dataset definitions, metadata and panel access for training and scoring.

A built dataset is two JSON files beside its panel: `dataset_meta.json`,
what the build observed (rows, entities, row loss, warnings, hashes), and
`dataset_spec.json`, what was asked for (each column's FeatureSpec, the
target, the interval and calendar). Several tools need the second without
the panel: `estimate_feature_warmup` prices a dataset's own features,
`check_leakage` maps a column name back to its catalog id, and
`inspect_dataset` reports both files. Reading the panel to answer those
would cost a Parquet read and a hash over every row for a question about a
few hundred bytes of JSON.

The spec is VERIFIED against the hash the build recorded before anything
uses it, by the same check `run_model_experiment` applies before it copies
the spec into a model: an edited `dataset_spec.json` (RSI period 14 changed
to 100, say) describes features the panel was not built from, and answering
from it would describe a dataset that does not exist.

Kept apart from `tools.py` so the discovery tools, which import nothing
from that module, can read a dataset too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from standard_quant_tools.error import ValidationError

from .. import artifacts as _artifacts
from ..specs import DatasetSpec, FeatureSpec
from .builder import dataset_spec_hash
from .integrity import verify_panel_hash

__all__ = [
    "is_external",
    "load_dataset_panel",
    "read_dataset_meta",
    "recorded_features",
    "verified_dataset_spec",
]


def read_dataset_meta(dataset_id: str) -> Tuple[Dict[str, Any], Path]:
    """A dataset's `dataset_meta.json` and its directory. The panel is not
    read."""
    directory = _artifacts.run_dir(dataset_id)
    meta_path = directory / "dataset_meta.json"
    if not meta_path.exists():
        raise ValidationError(
            f"no dataset with dataset_id={dataset_id!r} — "
            "dataset_meta.json is written last, so its absence also means a "
            "previous build_model_dataset call did not complete."
        )
    return _artifacts.load_json(str(meta_path)), directory


def verified_dataset_spec(
    dataset_id: str, meta: Dict[str, Any], directory: Path
) -> Dict[str, Any]:
    """`dataset_spec.json`, refused if it no longer matches the hash the
    build recorded.

    The version the stored hash was written under is honoured: a dataset
    persisted before versions existed is version 1, which hashed every
    field, and is recomputed that way rather than refused for having been
    built under an older form of the check.
    """
    stored_spec_hash = meta.get("spec_hash")
    spec_hash_version = int(meta.get("spec_hash_version", 1))
    spec_dict = _artifacts.load_json(str(directory / "dataset_spec.json"))
    if stored_spec_hash is not None:
        actual_spec_hash = dataset_spec_hash(
            DatasetSpec(**spec_dict), version=spec_hash_version
        )
        if actual_spec_hash != stored_spec_hash:
            raise ValidationError(
                f"dataset {dataset_id!r}: dataset_spec.json no longer matches "
                f"the hash recorded when it was built (expected {stored_spec_hash}, found "
                f"{actual_spec_hash}, hash version {spec_hash_version}). The panel was "
                "built from the original spec, so training would register a model whose "
                "bundled feature definitions differ from the data it learned on — rebuild "
                "the dataset instead. "
                + (
                    "An UPGRADE can also cause this for a version-1 hash without "
                    "anything being edited: that form covered every field of the "
                    "spec, so a release that added one changed it for every dataset "
                    "persisted earlier. Rebuilding records a version-2 hash, which "
                    "excludes fields nobody set and survives the next such release."
                    if spec_hash_version == 1
                    else ""
                )
            )
    return spec_dict


def is_external(meta: Dict[str, Any]) -> bool:
    """Registered by `register_external_panel` rather than built here: its
    columns were computed elsewhere and have no catalog definition."""
    return meta.get("storage") == "external" or meta.get("provider") == "external"


def recorded_features(spec_dict: Dict[str, Any]) -> List[FeatureSpec]:
    """The FeatureSpecs a recorded DatasetSpec carries, in column order."""
    return [FeatureSpec(**feature) for feature in spec_dict.get("features") or []]


def _load_external_panel_for(meta, dataset_id: str):
    """Re-read a referenced panel through the path that registered it."""
    from .external_panel import load_external_panel

    columns = meta.get("panel_columns") or {}
    path = meta.get("panel_path")
    if not path:
        raise ValidationError(
            f"dataset {dataset_id!r} is recorded as external but names no "
            "panel_path. The registration is unusable; register the panel "
            "again."
        )
    try:
        return load_external_panel(
            str(path),
            date_column=columns.get("date_column", "date"),
            entity_column=columns.get("entity_column", "entity"),
            targets=meta.get("targets"),
            target_column=columns.get("target_column", "target"),
            label_end_column=columns.get("label_end_column"),
            feature_columns=columns.get("feature_columns"),
            fmt=meta.get("panel_format"),
        )["panel"]
    except ValidationError as exc:
        raise ValidationError(
            f"dataset {dataset_id!r} points at {path}, which cannot be read "
            f"now -- {exc} Nothing was copied when it was registered, so an "
            "externally referenced dataset is only as good as the file it "
            "names."
        ) from exc


def load_dataset_panel(dataset_id: str):
    """
    Load a persisted dataset panel, verifying it is the one that was built.

    Extracted so every consumer of a dataset_id gets the integrity check,
    not just the training path. The check matters as much for analysis as
    for fitting: a feature report computed from an edited panel.parquet
    would describe data that no recorded dataset hash covers, which is a
    quieter failure than a wrong model but the same kind.

    Returns (panel, meta, directory). The directory comes back because
    callers need it for the sibling artifacts written next to the panel --
    run_model_experiment reads dataset_spec.json from it to verify the spec
    hash as well as the data hash.
    """
    meta, directory = read_dataset_meta(dataset_id)
    # An externally registered panel has no panel.parquet -- the whole point
    # is that nothing was copied. The hash check below is UNCHANGED and runs
    # on both, because it hashes the loaded frame rather than the file: the
    # engine reads the panel whole either way, so integrity costs one pass
    # over data already in memory.
    if meta.get("storage") == "external":
        panel = _load_external_panel_for(meta, dataset_id)
        panel_path = meta.get("panel_path")
        written_parquet = None
    else:
        panel_path = directory / "panel.parquet"
        panel = _artifacts.load_artifact(str(panel_path))
        written_parquet = panel_path

    # The panel is reloaded from disk and its hash was recorded at build
    # time, but nothing previously re-derived it -- so an edited
    # panel.parquet trained a model whose manifest recorded the ORIGINAL
    # panel's hash, making the lineage actively misleading rather than
    # merely incomplete. The hash is checked in the form the dataset
    # recorded it: version 2 does not depend on the pandas version, and a
    # version-1 hash is also tried under the other pandas's dtype names and
    # datetime resolutions, so a dataset built under pandas 3 loads under
    # pandas 2 and the reverse. The recorded value is never rewritten:
    # manifests and fold node hashes already carry it.
    verify_panel_hash(
        panel,
        meta,
        dataset_id=dataset_id,
        panel_path=panel_path,
        written_parquet=written_parquet,
    )
    return panel, meta, directory
