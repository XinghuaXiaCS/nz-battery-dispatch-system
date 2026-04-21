
CREATE OR REPLACE VIEW inference_view AS
-- Inference scores all rows that have valid features; target_price_t_plus_1 may be
-- NULL for the most recent timestamp (we don't yet know t+1 when predicting t+1).
SELECT * FROM feature_mart;
