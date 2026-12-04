-- Risk band summary for the out-of-time test cohort (B01 = lowest predicted PD).
SELECT
    band,
    COUNT(*)                                   AS loans,
    AVG(pd_hat)                                AS avg_pd,
    AVG(bad)                                   AS bad_rate,
    AVG(int_rate)                              AS avg_apr,
    SUM(funded_amnt)                           AS lent_gbp,
    100 * SUM(exp_npv)  / SUM(funded_amnt)     AS expected_npv_per_100,
    100 * SUM(real_npv) / SUM(funded_amnt)     AS realised_npv_per_100,
    AVG(CASE WHEN exp_npv > 0 THEN 1 ELSE 0 END) AS share_approved_by_cutoff
FROM scored
GROUP BY band
ORDER BY band;
