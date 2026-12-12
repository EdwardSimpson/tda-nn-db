# tda-nn-db

Neural network weights stored in SQLite and analyzed with topological data analysis (TDA).
CS541 Database Systems final project, Edward Simpson, SUNY Poly, Fall 2026.

The project stores every weight of every training snapshot as a row in SQLite, runs TDA on the weights
and on the networks' activations, saves every result back to the database, and compares networks with SQL.
It covers 19 networks, from a 1,184-weight MLP to language models with 28 million weights.

The full write-up is the report page: [`website/CS541/Final_Project/index.html`](website/CS541/Final_Project/index.html).

## Setup

```
pip install -r requirements.txt
```

Optional: `torch` builds the CNN, `transformers` downloads the language models, and `gudhi` adds ring counts.

## Running it

Network weights are not in the repo. Build them first:

```
python networks/train_networks.py            # build every missing network (downloads the language models)
python networks/train_networks.py --sweeps   # also the size-sweep versions
```

Then analyze:

```
python run/analyze_network.py networks/medium   # one network
python run/analyze_all.py                       # every network, then the report and figures
```

## What's in the repo

```
networks/   one folder per network, each with a train_<name>.py that builds or downloads it
run/        analysis only: analyze_network.py, analyze_all.py, null_models.py, make_report.py, figures.py
tdann/      the library: filtrations, topology, SQLite storage, and the SQL schema and queries (tdann/sql/)
website/    the report page
outputs/    created by the analysis: one run.db per network, results.db, summary.txt, figures/
```

## How it works

For each network, `run/analyze_network.py` handles one snapshot at a time:

1. Load the snapshot's weights (`.npz`, PyTorch `.pt`/`.bin`, or `.safetensors`).
2. Insert every weight and bias into `outputs/<network>/run.db`.
3. Read them back from the database.
4. Run the topological analysis and insert the results.

`run/make_report.py` then combines every run into `outputs/results.db` and draws the figures.

The schema is in `tdann/sql/network_schema.sql` (14 tables). The `weight` table has one row per weight,
keyed by (network, snapshot, layer, input unit, output unit). The named report queries are in
`tdann/sql/network_queries.sql`.

## What it measures

- **Neural persistence:** a topological summary of each layer's weights.
- **Class crossing:** how well the classes separate in the network's activations.
- **Loops and Betti curves:** the shape of the activations at every scale.
- **Mapper graphs:** a graph summary of the activations, scored by node purity.
- **Blobs and rings:** the shape of each first-layer neuron's weights as an image.

## Main findings

- Neural persistence mostly tracks how spread out the weight values are. It barely changes when a trained
  network's weights are shuffled.
- Measures on the activations (class crossing, Mapper purity, loops) do follow learning, as long as they
  are compared against the raw inputs.
- Both results hold for the small MLPs, the CNN, and 10 language models (Pythia-14M with 5 seeds, and
  TinyStories at 5 sizes).

## References

- Rieck et al. *Neural Persistence.* ICLR 2019. https://arxiv.org/abs/1812.09764
- Girrbach et al. *Addressing caveats of neural persistence with deep graph persistence.* TMLR 2023. https://arxiv.org/abs/2307.10865
- Ballester, Casacuberta, Escalera. *Topological Data Analysis for Neural Network Analysis: A Comprehensive Survey.* 2023. https://arxiv.org/abs/2312.05840
- Singh, Mémoli, Carlsson. *Topological Methods for the Analysis of High Dimensional Data Sets and 3D Object Recognition.* 2007.
- Biderman et al. *Pythia.* ICML 2023. https://arxiv.org/abs/2304.01373
- van der Wal et al. *PolyPythias.* ICLR 2025. https://arxiv.org/abs/2503.09543
- Eldan, Li. *TinyStories.* 2023. https://arxiv.org/abs/2305.07759
