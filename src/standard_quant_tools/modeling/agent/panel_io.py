"""File boundary shared by the execution and option panel builders."""

from __future__ import annotations

import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import pandas as pd

from standard_quant_tools.data import external
from standard_quant_tools.error import ValidationError

from .. import artifacts
from .models import RegisterExternalPanelInput, RegisterExternalPanelResult


def read_tape(path: str, *, string_columns: tuple[str, ...] = ()) -> pd.DataFrame:
    """Read one local tape inside the same boundary as register_external_panel.

    CSV inference must not collapse order ids 001 and 1, or interpret the
    symbol NA as missing. Parquet carries its own types. Keep the file open
    for the read so a reader cannot reinterpret a path as a URL or dataset.
    """
    resolved = external.resolve_path(path)
    suffix = resolved.suffix.lower()
    if not resolved.is_file() or suffix not in {".csv", ".parquet", ".pq"}:
        raise ValidationError("Expected a single local CSV or Parquet file.")

    import pyarrow as pa
    import pyarrow.csv as csv
    import pyarrow.parquet as parquet

    try:
        with resolved.open("rb") as source:
            if suffix == ".csv":
                options = csv.ConvertOptions(
                    column_types={name: pa.string() for name in string_columns},
                    strings_can_be_null=True,
                    null_values=[""],
                )
                table = csv.read_csv(source, convert_options=options)
            else:
                table = parquet.read_table(source)
        if len(set(table.column_names)) != len(table.column_names):
            raise ValidationError(f"Duplicate column names in {resolved.name}.")
        return table.to_pandas()
    except (pa.ArrowException, OSError, UnicodeError) as exc:
        raise ValidationError(
            f"Could not read {resolved.name} as a tape: {exc}"
        ) from exc


def save_panel(frame: pd.DataFrame, *, name: str) -> str:
    """A comparison has no dataset id. Address it by its full contents."""
    from standard_quant_tools.audit.hashing import canonical_frame_hash

    digest = canonical_frame_hash(frame)
    return artifacts.save_artifact(
        frame, run_id=f"panel_{digest}", name=name, overwrite=True
    )


def register_panel(
    panel: pd.DataFrame, *, source: str, registration: dict[str, Any]
) -> RegisterExternalPanelResult:
    """Reuse the external dataset contract, including hashes and purge metadata."""
    from .tools import _register_external_panel

    dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
    directory = artifacts.run_dir(dataset_id)
    directory.mkdir(parents=True, exist_ok=False)
    path = None
    try:
        path = artifacts.save_artifact(panel, run_id=dataset_id, name=source)
        return _register_external_panel(
            RegisterExternalPanelInput(**registration, path=path, source=source),
            dataset_id=dataset_id,
        )
    except Exception:
        # Only clean up the files we just created. Leave the directory
        # intact if the metadata commit succeeded.
        if path is not None and not (directory / "dataset_meta.json").exists():
            for created in (Path(path), directory / "dataset_spec.json"):
                with suppress(OSError):
                    created.unlink()
        with suppress(OSError):
            directory.rmdir()
        raise
