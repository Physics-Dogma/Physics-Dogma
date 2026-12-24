# Physics Dogma simulator

[Physics Dogma examples](examples/README.md)

The examples cover robot interaction with elastic and plastic solids, liquids, grains, cloth and hair, flight and marine dynamics. The five-ball experiment includes the recorded agent decisions and a verification script.

## Run from the repository root

```sh
conda env create -f environment.yml
conda activate compliant_finger
pip install -e .
python examples/a_tennis_ball/tennis_ball.py --help
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/q_sports_ball_rom/verify.py
```

The native build scripts are in [scripts/build](scripts/build/). The validation measurements and tennis-ball fitting code are in [experiments](experiments/).

[Granular SSDEM example](examples/ssdem_hourglass/README.md) shows the Panda flipping a sealed hourglass with 3,468 grains.

## Streamlit GUI

Launch an interactive web GUI covering all examples (configuration, live run logs, results, media, and documentation):

```sh
pip install -e ".[gui]"   # or: uv pip install -e ".[gui]"
streamlit run streamlit_app.py
```
