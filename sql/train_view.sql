
CREATE OR REPLACE VIEW train_view AS
SELECT * FROM feature_mart
WHERE target_price_t_plus_1 IS NOT NULL;
