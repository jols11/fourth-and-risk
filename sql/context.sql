SELECT season, distance, zone, situation, count(*) AS n, round(avg(go),5) AS go_rate
FROM decisions GROUP BY GROUPING SETS ((season), (distance), (zone), (situation),
 (season, distance, zone, situation))
ORDER BY ALL;
