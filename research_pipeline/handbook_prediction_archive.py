"""Bounded structural preflight for frozen Handbook prediction archives."""

from io import BytesIO
import re
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from research_pipeline.handbook_data import SNAPSHOT_LIMIT, SOURCE_ROWS


def preflight_predictions(snapshot: bytes, arms, rows: int) -> None:
    """Inspect the same verified bytes that replay will subsequently load.

    The archive is not extracted. Accept only unambiguous, bounded numeric NPY
    vectors. Scenario is optional for older synthetic replay fixtures.
    """
    if type(rows) is not int or not 0 < rows <= SOURCE_ROWS:
        raise ValueError("Invalid prediction archive row count")
    arms = set(arms)
    reserved = {"row_ids", "days", "labels", "scenario"}
    if (len(arms) > 64 or arms & reserved or
            any(not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name) for name in arms)):
        raise ValueError("Invalid prediction archive arm names")
    required = {name + ".npy" for name in arms | (reserved - {"scenario"})}
    allowed = required | {"scenario.npy"}
    try:
        with ZipFile(BytesIO(snapshot)) as archive:
            members = archive.infolist()
            names = [member.filename for member in members]
            if (len(names) != len(set(names)) or not required <= set(names) <= allowed):
                raise ValueError("Prediction archive members differ from the expected vectors")
            if sum(member.file_size for member in members) > SNAPSHOT_LIMIT:
                raise ValueError("Prediction archive exceeds the expanded size limit")
            for member in members:
                if (member.orig_filename != member.filename or member.flag_bits & 1 or
                        member.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or
                        member.file_size > rows * 8 + 10_012):
                    raise ValueError("Unsupported prediction archive member")
                with archive.open(member) as stream:
                    version = np.lib.format.read_magic(stream)
                    reader = {(1, 0): np.lib.format.read_array_header_1_0,
                              (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                    if reader is None:
                        raise ValueError("Unsupported prediction NPY version")
                    shape, _, dtype = reader(stream, max_header_size=10_000)
                    integer = member.filename[:-4] in reserved
                    if (shape != (rows,) or dtype.kind not in ("iu" if integer else "fiu") or
                            not 0 < dtype.itemsize <= 8 or
                            stream.tell() + rows * dtype.itemsize != member.file_size):
                        raise ValueError("Invalid prediction archive vector header or length")
    except (BadZipFile, EOFError, OverflowError, OSError, RuntimeError) as error:
        raise ValueError("Invalid prediction archive") from error
