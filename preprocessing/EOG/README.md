# EOG preprocessing

Placeholder: a teammate will fill this folder.

Use `preprocessing/to_250hz.py` for any 2500 Hz -> 250 Hz step, and follow the shared rules in
`preprocessing/README.md`. The EEG pipeline's eye-removal step already derives H = hEOG_L - hEOG_R and
V = vEOG_U - vEOG_D (see `preprocessing/EEG/eye.py`); missing EOG samples (sub03, `damaged_channels`) stay NaN.
