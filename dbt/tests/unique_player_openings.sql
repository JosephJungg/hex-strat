-- fct_player_openings must have exactly one row per (game, player).
select game_id, player, count(*) as n
from {{ ref('fct_player_openings') }}
group by 1, 2
having count(*) > 1
