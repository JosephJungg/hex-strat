-- One row per player per finished game: both opening settlements as a pair.
-- Training data for hexstrat.model. The bot builds the same features live in
-- hexstrat.model.pair_features; tests/test_model.py checks they agree.
--
-- Settlements are judged as a pair because they work together: two strong spots
-- on the same resources are worth less than two that complement each other.
with placements as (
    select * from {{ ref('fct_opening_placements') }}
)

select
    run_id,
    game_id,
    player,
    seat,
    max(case when won then 1 else 0 end) = 1                     as won,
    sum(pips)                                                     as pips_total,
    min(pips)                                                     as pips_min,
    sum(pips_wood)                                                as pips_wood,
    sum(pips_brick)                                               as pips_brick,
    sum(pips_sheep)                                               as pips_sheep,
    sum(pips_wheat)                                               as pips_wheat,
    sum(pips_ore)                                                 as pips_ore,
    -- resources the pair produces at all (every non-desert tile has a number, so pips > 0)
    case when sum(pips_wood)  > 0 then 1 else 0 end
      + case when sum(pips_brick) > 0 then 1 else 0 end
      + case when sum(pips_sheep) > 0 then 1 else 0 end
      + case when sum(pips_wheat) > 0 then 1 else 0 end
      + case when sum(pips_ore)   > 0 then 1 else 0 end           as n_resources,
    sum(case when port_resource is not null then 1 else 0 end)    as n_ports
from placements
group by run_id, game_id, player, seat
-- Fault cleaning can drop one of a player's two settlements; a lone spot isn't a pair.
having count(*) = 2
