# Hydrogen diffusion in Al-Mg-Zr: model explorer

Simple Streamlit app for the project model (Gaussian Process trained on 2,592 kMC runs).

## Run

```
cd D:\R&D\App
python -m streamlit run app.py
```

Opens at http://localhost:8501. (Do not add `--server.runOnSave true`; with it the page kept re-rendering in testing.)

## Pages

- **Predict D**: choose Mg and Zr (at.% or wt.%), vacancies and temperature. Shows D, log10 D with its 90 % range,
  the activation energy, the curve across temperature (optionally against the same alloy without Zr), a CSV
  download, and the diffusion distance and time.
- **Compare alloys**: six alloys (Alloy 1, Alloy 2, Target, Pure Al, Al-Mg, Al-Zr) with editable compositions,
  D and Q at one temperature, and overlaid curves.

The banner, the alloy lattice (solute atoms placed at random on the visible surface sites in the chosen fraction,
at least one atom for any non-zero amount) and the animated H hop are drawn as SVG in `visuals.py`.

## Files

- `build_models.py` fits the models and writes `artifacts/` (about 2 minutes). Rerun only if the data change.
- `requirements.txt` pins the versions used to save the models.
- `extras/` holds the removed pages (mechanisms, accuracy, method and limits); they are not used by the app.
