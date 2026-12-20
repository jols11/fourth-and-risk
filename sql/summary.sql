WITH teams AS (
 SELECT season, posteam, count(*) AS n, sum(go) AS attempts, avg(go) AS rate,
        countif(action='punt') AS punts, countif(action='field_goal') AS kicks
 FROM decisions GROUP BY season, posteam
), league AS (
 SELECT season, avg(go) AS league_rate FROM decisions GROUP BY season
)
SELECT *, rate - lag(rate) OVER (PARTITION BY posteam ORDER BY season) AS annual_change
FROM teams JOIN league USING(season) ORDER BY season, posteam;
