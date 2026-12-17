"""Run the reference analysis or extract measurements from the course movie."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from . import morphology, spatial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Original ImageJ TCYX movie. Omit for the table demo.")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Output directory")
    args = parser.parse_args()
    example = Path(__file__).resolve().parents[1] / "example"
    out = args.output.resolve()
    if out == example or example in out.parents or out / "tables" == example:
        parser.error("Choose an output directory outside the reference tables.")
    tables = example
    if args.input:
        if not args.input.is_file():
            parser.error(f"File not found: {args.input}")
        from . import pipeline, qc
        tables = out / "tables"
        pipeline.run(args.input, tables)
        qc.run(args.input, tables, out / "qc")
    plots = out / "analysis"
    plots.mkdir(exist_ok=True, parents=True)
    morphology.run(tables, plots)
    spatial.run(tables, plots)
    print(f"Analysis saved to {plots}")


if __name__ == "__main__":
    main()
