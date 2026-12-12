-- tda-nn-db schema: network weights and their topology
DROP TABLE IF EXISTS probe;
DROP TABLE IF EXISTS mapper_result;
DROP TABLE IF EXISTS curve_feature;
DROP TABLE IF EXISTS betti_curve;
DROP TABLE IF EXISTS receptive_field_result;
DROP TABLE IF EXISTS neuron_result;
DROP TABLE IF EXISTS activation_result;
DROP TABLE IF EXISTS bias;
DROP TABLE IF EXISTS net_result;
DROP TABLE IF EXISTS np_result;
DROP TABLE IF EXISTS weight;
DROP TABLE IF EXISTS epoch;
DROP TABLE IF EXISTS layer;
DROP TABLE IF EXISTS network;

CREATE TABLE network (
  id        INTEGER PRIMARY KEY,
  name      TEXT NOT NULL,
  layers    TEXT NOT NULL,          -- e.g. "64-64-32-10"
  n_weights INTEGER NOT NULL,
  dataset   TEXT
);

-- One row per weight matrix
CREATE TABLE layer (
  network_id INTEGER NOT NULL REFERENCES network(id),
  layer      INTEGER NOT NULL,
  name       TEXT NOT NULL,         -- e.g. "W0" or "gpt_neox.layers.0.mlp.dense_h_to_4h.weight"
  n_in       INTEGER NOT NULL,
  n_out      INTEGER NOT NULL,
  has_bias   INTEGER NOT NULL,
  PRIMARY KEY (network_id, layer)
);

CREATE TABLE epoch (
  network_id INTEGER NOT NULL REFERENCES network(id),
  epoch      INTEGER NOT NULL,
  step       INTEGER,               -- checkpoint step (language models), else NULL
  train_acc  REAL,
  test_acc   REAL,
  loss       REAL,
  PRIMARY KEY (network_id, epoch)
);

-- One row per weight: from neuron src to neuron dst
CREATE TABLE weight (
  network_id INTEGER NOT NULL,
  epoch      INTEGER NOT NULL,
  layer      INTEGER NOT NULL,
  src        INTEGER NOT NULL,
  dst        INTEGER NOT NULL,
  value      REAL NOT NULL,
  PRIMARY KEY (network_id, epoch, layer, src, dst),
  FOREIGN KEY (network_id, epoch) REFERENCES epoch(network_id, epoch)
) WITHOUT ROWID;

-- One row per bias
CREATE TABLE bias (
  network_id INTEGER NOT NULL,
  epoch      INTEGER NOT NULL,
  layer      INTEGER NOT NULL,
  dst        INTEGER NOT NULL,
  value      REAL NOT NULL,
  PRIMARY KEY (network_id, epoch, layer, dst)
) WITHOUT ROWID;

-- Neural persistence per layer and epoch
CREATE TABLE np_result (
  network_id INTEGER NOT NULL,
  epoch      INTEGER NOT NULL,
  layer      INTEGER NOT NULL,
  n_in       INTEGER NOT NULL,
  n_out      INTEGER NOT NULL,
  np         REAL NOT NULL,        -- raw value
  np_norm    REAL NOT NULL,        -- normalized to 0..1
  vineyard   REAL,                 -- change since the previous epoch
  PRIMARY KEY (network_id, epoch, layer)
);

-- Whole-network measures per epoch
CREATE TABLE net_result (
  network_id    INTEGER NOT NULL,
  epoch         INTEGER NOT NULL,
  net_np        REAL,     -- NP of the whole network
  net_np_norm   REAL,
  weight_spread REAL NOT NULL,     -- std of |w| / max|w|
  PRIMARY KEY (network_id, epoch)
);

-- Activation, neuron and receptive-field results
-- Rips on the last hidden layer's activations (values relative to the diameter)
CREATE TABLE activation_result (
  network_id     INTEGER NOT NULL,
  epoch          INTEGER NOT NULL,
  layer          INTEGER NOT NULL,     -- layer whose outputs are used
  n_points       INTEGER NOT NULL,
  h0_total       REAL NOT NULL,        -- total H0 persistence
  h1_count       INTEGER NOT NULL,     -- loops lasting >= 5% of the diameter
  h1_max         REAL NOT NULL,        -- longest-lived loop
  class_crossing REAL NOT NULL,        -- 0 = classes separate
  landscape_h0   REAL NOT NULL,        -- first landscape L2 norm
  landscape_h1   REAL NOT NULL,
  PRIMARY KEY (network_id, epoch)
);

-- Rips on the widest hidden layer's neurons
CREATE TABLE neuron_result (
  network_id INTEGER NOT NULL,
  epoch      INTEGER NOT NULL,
  layer      INTEGER NOT NULL,
  n_neurons  INTEGER NOT NULL,
  groups     INTEGER NOT NULL,         -- clusters (= n_neurons: no grouping)
  loops      INTEGER NOT NULL,
  h0_median  REAL NOT NULL,            -- typical nearest-neuron distance
  h1_max     REAL NOT NULL,
  PRIMARY KEY (network_id, epoch)
);

-- Cubical filtration of first-layer weights as images
CREATE TABLE receptive_field_result (
  network_id INTEGER NOT NULL,
  epoch      INTEGER NOT NULL,
  n_fields   INTEGER NOT NULL,
  side       INTEGER NOT NULL,         -- image size: side x side
  blobs      REAL NOT NULL,            -- mean blobs per neuron
  rings      REAL,                     -- mean rings per neuron (NULL without gudhi)
  PRIMARY KEY (network_id, epoch)
);

-- Betti curves of the activations
CREATE TABLE betti_curve (
  network_id INTEGER NOT NULL,
  epoch      INTEGER NOT NULL,
  dim        INTEGER NOT NULL,
  step       INTEGER NOT NULL,
  scale      REAL NOT NULL,
  betti      INTEGER NOT NULL,
  PRIMARY KEY (network_id, epoch, dim, step)
) WITHOUT ROWID;

-- Dips and peaks of the training curves
CREATE TABLE curve_feature (
  network_id  INTEGER NOT NULL,
  curve       TEXT NOT NULL,           -- test_acc, train_acc, loss, mean_np
  kind        TEXT NOT NULL,           -- dip or peak
  epoch       INTEGER NOT NULL,        -- where it is
  value       REAL NOT NULL,
  persistence REAL                     -- NULL = global min/max
);

-- Mapper graph of the activations
CREATE TABLE mapper_result (
  network_id INTEGER NOT NULL,
  epoch      INTEGER NOT NULL,
  nodes      INTEGER NOT NULL,
  edges      INTEGER NOT NULL,
  components INTEGER NOT NULL,
  loops      INTEGER NOT NULL,
  purity     REAL NOT NULL,            -- share of points in their node's majority class
  PRIMARY KEY (network_id, epoch)
);

-- The probe inputs, with baselines: the raw inputs and chance
CREATE TABLE probe (
  network_id      INTEGER NOT NULL REFERENCES network(id),
  description     TEXT NOT NULL,
  n_points        INTEGER NOT NULL,
  n_classes       INTEGER NOT NULL,
  raw_crossing    REAL,              -- class crossing of the raw inputs
  raw_loops       INTEGER,           -- loops of the raw inputs
  raw_purity      REAL,              -- Mapper purity of the raw inputs
  chance_crossing REAL NOT NULL      -- mean over 20 label shuffles
);
