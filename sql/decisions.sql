CREATE TABLE audited AS
SELECT *, CASE
 WHEN down IS DISTINCT FROM 4 THEN '01 other downs or events'
 WHEN qtr IS NULL OR qtr NOT BETWEEN 1 AND 4 THEN '02 outside regulation'
 WHEN timeout IS DISTINCT FROM 0 OR penalty IS DISTINCT FROM 0 THEN '03 penalty, timeout or unknown'
 WHEN qb_kneel IS DISTINCT FROM 0 OR qb_spike IS DISTINCT FROM 0
   OR play_type IS NULL OR play_type NOT IN ('punt','field_goal','pass','run') THEN '04 ambiguous, nullified or clock play'
 WHEN posteam IS NULL OR defteam IS NULL OR score_differential IS NULL
   OR yardline_100 IS NULL OR yardline_100 NOT BETWEEN 1 AND 99
   OR ydstogo IS NULL OR ydstogo NOT BETWEEN 1 AND yardline_100
   OR game_seconds_remaining IS NULL OR game_seconds_remaining NOT BETWEEN 0 AND 3600
   THEN '05 invalid context'
 ELSE '06 retained' END AS stage
FROM raw;

CREATE TABLE decisions AS
SELECT season, game_id, play_id, posteam, defteam, qtr, score_differential,
       yardline_100, ydstogo, game_seconds_remaining,
       CASE WHEN play_type IN ('run','pass') THEN 'go' ELSE play_type END AS action,
       (play_type IN ('run','pass'))::INT AS go,
       CASE WHEN ydstogo <= 1 THEN '1' WHEN ydstogo <= 3 THEN '2–3'
            WHEN ydstogo <= 6 THEN '4–6' ELSE '7+' END AS distance,
       floor(yardline_100/10)::INT * 10 AS zone,
       CASE WHEN score_differential > 0 THEN 'Ahead' WHEN score_differential < 0 THEN 'Behind'
            ELSE 'Tied' END AS situation
FROM audited WHERE stage='06 retained';
