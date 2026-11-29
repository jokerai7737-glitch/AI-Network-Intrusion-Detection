# Data directory

The repository does **not** include real CIC-IDS2017 traffic captures or the
large synthetic training CSV. Generate a small synthetic CSV with:

```bash
python -m src.synthetic_data
```

This generated data is only a reproducible pipeline/demo fixture. Its numeric
features are sampled from class-specific artificial distributions; it is not
traffic captured from a network and it is not a substitute for CIC-IDS2017.

The small `data/processed/X_test.npy` and `y_test.npy` files are retained only
so the Streamlit dashboard can demonstrate inference immediately after setup.
Running preprocessing regenerates all train/validation/test arrays.
