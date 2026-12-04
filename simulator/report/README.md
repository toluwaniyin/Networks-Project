# Final research report

Faith Odunsi and Toluwaniyin Ojo-Osagie

`main.tex` is the source. It includes the vector figures in `../plots/`, which the experiment runner writes from the same runs as the CSVs in `../results/`.

From the Git repository root, regenerate the evaluation and calibration tables and run the tests:

```sh
python -m pytest -q tests simulator/tests
python -m simulator.experiments
python -m simulator.calibration.validate --output simulator/calibration/validation_results.csv
```

Compile from this directory using Tectonic or a TeX distribution with latexmk:

```sh
cd simulator/report
tectonic main.tex
# With TeX Live or MacTeX:
latexmk -pdf main.tex
```

The paper uses the saved run for the reported optimization timings. CPU timing varies between runs. GPU and network calibration observations and methodology are documented in [calibration sources](../calibration/sources.md). The eight controlled experiment datasets and figures are indexed in the [experiment guide](../experiments/README.md).
