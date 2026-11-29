"""Count final source PNG dimensions for each release and split from PNG IHDR data."""
from collections import Counter
import csv
from pathlib import Path
import os
import struct


def main():
    run = Path(os.environ["REVISION_RUN"])
    counts = Counter()
    for cohort in ("ptbxl", "chapman"):
        with (run / f"{cohort}_manifest.csv").open() as stream:
            for row in csv.DictReader(stream):
                with (run / "assets" / row["record_id"]).with_suffix(".png").open("rb") as png:
                    header = png.read(24)
                if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
                    raise ValueError(row["record_id"])
                width, height = struct.unpack(">II", header[16:])
                counts[cohort, row["split"], width, height] += 1
    with (run / "publication" / "render_dimensions.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["cohort", "split", "width_px", "height_px", "recordings"])
        writer.writerows((*group, count) for group, count in sorted(counts.items()))


if __name__ == "__main__":
    main()
