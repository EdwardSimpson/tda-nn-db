-- Network queries for the TDANN database

-- @weights_summary  Weight stats per layer, last epoch
SELECT layer, COUNT(*) AS n_weights,
       ROUND(MIN(value), 4) AS min_w, ROUND(AVG(value), 4) AS mean_w,
       ROUND(MAX(value), 4) AS max_w, ROUND(AVG(ABS(value)), 4) AS mean_abs_w
FROM weight
WHERE network_id = :net
  AND epoch = (SELECT MAX(epoch) FROM weight WHERE network_id = :net)
GROUP BY layer ORDER BY layer;

-- @np_by_epoch  Mean NP and test accuracy per epoch
SELECT e.epoch, ROUND(AVG(r.np_norm), 4) AS mean_np_norm, e.test_acc
FROM epoch e
JOIN np_result r ON r.network_id = e.network_id AND r.epoch = e.epoch
WHERE e.network_id = :net
GROUP BY e.epoch ORDER BY e.epoch;

-- @np_by_layer  NP per layer, first vs. last epoch
SELECT f.layer, f.n_in || 'x' || f.n_out AS shape,
       ROUND(f.np_norm, 4) AS first_epoch, ROUND(l.np_norm, 4) AS last_epoch
FROM np_result f
JOIN np_result l ON l.network_id = f.network_id AND l.layer = f.layer
WHERE f.network_id = :net
  AND f.epoch = (SELECT MIN(epoch) FROM np_result WHERE network_id = :net)
  AND l.epoch = (SELECT MAX(epoch) FROM np_result WHERE network_id = :net)
ORDER BY f.layer;

-- @last_big_change  Last epoch where mean NP changed by at least :tol
WITH m AS (
  SELECT epoch, AVG(np_norm) AS np FROM np_result
  WHERE network_id = :net GROUP BY epoch
)
SELECT MAX(epoch) FROM (
  SELECT epoch, ABS(np / LAG(np) OVER (ORDER BY epoch) - 1) AS rel FROM m
) WHERE rel >= :tol;

-- @net_by_epoch  Whole-network NP, weight spread and movement per epoch
SELECT n.epoch, ROUND(n.net_np_norm, 4) AS net_np_norm, ROUND(n.weight_spread, 4) AS weight_spread,
       ROUND(AVG(r.vineyard), 5) AS mean_vineyard
FROM net_result n
JOIN np_result r ON r.network_id = n.network_id AND r.epoch = n.epoch
WHERE n.network_id = :net
GROUP BY n.epoch ORDER BY n.epoch;

-- @layer_movement  Total vineyard distance per layer
SELECT layer, n_in || 'x' || n_out AS shape, ROUND(SUM(vineyard), 4) AS total_movement
FROM np_result
WHERE network_id = :net
GROUP BY layer ORDER BY total_movement DESC;

-- Other filtrations
-- @activation_by_epoch  Activation measures per epoch
SELECT a.epoch, ROUND(a.class_crossing, 3) AS class_crossing, ROUND(a.h0_total, 2) AS h0_total,
       a.h1_count, ROUND(a.h1_max, 3) AS h1_max, ROUND(a.landscape_h1, 4) AS landscape_h1, e.test_acc
FROM activation_result a
JOIN epoch e ON e.network_id = a.network_id AND e.epoch = a.epoch
WHERE a.network_id = :net
ORDER BY a.epoch;

-- @filtrations_first_last  Every measure, first vs. last epoch
WITH ends AS (
  SELECT MIN(epoch) AS first, MAX(epoch) AS last FROM activation_result WHERE network_id = :net
), m AS (
  SELECT epoch, 'activation Rips' AS filtration, 'class crossing' AS measure, class_crossing AS v
    FROM activation_result WHERE network_id = :net
  UNION ALL SELECT epoch, 'activation Rips', 'H0 total persistence', h0_total
    FROM activation_result WHERE network_id = :net
  UNION ALL SELECT epoch, 'activation Rips', 'H1 loops (>= 5% diam)', h1_count
    FROM activation_result WHERE network_id = :net
  UNION ALL SELECT epoch, 'activation Rips', 'H1 landscape norm', landscape_h1
    FROM activation_result WHERE network_id = :net
  UNION ALL SELECT epoch, 'neuron Rips', 'neuron groups / neurons', 1.0 * groups / n_neurons
    FROM neuron_result WHERE network_id = :net
  UNION ALL SELECT epoch, 'neuron Rips', 'median H0 lifetime', h0_median
    FROM neuron_result WHERE network_id = :net
  UNION ALL SELECT epoch, 'cubical', 'blobs per receptive field', blobs
    FROM receptive_field_result WHERE network_id = :net
  UNION ALL SELECT epoch, 'cubical', 'rings per receptive field', rings
    FROM receptive_field_result WHERE network_id = :net
  UNION ALL SELECT epoch, 'Mapper', 'node label purity', purity
    FROM mapper_result WHERE network_id = :net
)
SELECT filtration, measure,
       ROUND(MAX(CASE WHEN epoch = ends.first THEN v END), 3) AS first_epoch,
       ROUND(MAX(CASE WHEN epoch = ends.last THEN v END), 3) AS last_epoch
FROM m, ends
GROUP BY filtration, measure
ORDER BY filtration, measure;

-- @euler_curve  Betti numbers and Euler characteristic, last epoch
SELECT step, ROUND(scale, 2) AS scale,
       SUM(CASE WHEN dim = 0 THEN betti END) AS b0,
       SUM(CASE WHEN dim = 1 THEN betti END) AS b1,
       SUM(CASE WHEN dim = 0 THEN betti ELSE -betti END) AS euler
FROM betti_curve
WHERE network_id = :net AND epoch = (SELECT MAX(epoch) FROM betti_curve WHERE network_id = :net)
GROUP BY step ORDER BY step;

-- @mapper_first_last  Mapper graph, first and last epoch
SELECT epoch, nodes, edges, components, loops, ROUND(purity, 3) AS purity
FROM mapper_result
WHERE network_id = :net
  AND epoch IN ((SELECT MIN(epoch) FROM mapper_result WHERE network_id = :net),
                (SELECT MAX(epoch) FROM mapper_result WHERE network_id = :net))
ORDER BY epoch;

-- @curve_features  Dips and peaks of the training curves
SELECT curve, kind, epoch, ROUND(value, 4) AS value,
       CASE WHEN persistence IS NULL THEN 'global' ELSE ROUND(persistence, 3) END AS persistence
FROM curve_feature
WHERE network_id = :net AND (persistence IS NULL OR persistence >= 0.05)
ORDER BY curve, kind, persistence IS NOT NULL, persistence DESC;
