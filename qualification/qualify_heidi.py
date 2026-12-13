"""Verify the named lite bots in the final, Torch-free product filesystem: Nelli 1.0
(heidi05, VRPO3) against heidi-reference.json and Nelli 1.1 (nelli11, the new base
network) against heidi12-reference.json, Nelli 1.5 (nelli15, vrpo4sym_v1) against
nelli15-reference.json, all Python LiteAgent C1H references, and hosted Nelli 1.6 (nelli16,
HostedLiteAgent options "c1h_look": C1H plus the endgame look-ahead, showing fix off as in the server
process) against nelli16-hosted-reference.json (nine cursor words; checkpoint lite.v3), and hosted
Nelli 1.7 (nelli17: the same on the P4 network, HostedLiteAgent model "p4") against
nelli17-hosted-reference.json, and hosted Nelli 1.8 (nelli18: Nelli 1.7 with root-only Sym2,
HostedLiteAgent options "c1h_look_sym2" on "p4") against nelli18-hosted-reference.json, and hosted Nelli 2.0
(nelli20, release of 13 December 2026: Nelli 1.8 on the A0 network with searched sooli acceptance at 128 worlds and
searched sooli play at 64, HostedLiteAgent options "c1h_look_sym2_sooli128" on "a0", showing fix off) against
nelli20-hosted-reference.json (the six lite deals plus seeded deals that reach sooli offers and sooli play)."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / 'engine/src'), str(root / 'ai')]
assert importlib.util.find_spec('torch') is None
from tuppi_server.hosted_bot import HostedLiteAgent, lite_options
from tuppi_ai.bridge import action_id
from tuppi_engine import ExplicitDeal, apply_match_action, begin_explicit_deal, create_match, match_observation_for
from tuppi_engine.trusted import trusted_transitions
from tuppi_rules import MatchScore, RulesetId
from tuppi_rules.cards import FULL_DECK, card_to_index

assert lite_options() == 'off', 'New bot must remain opt-in'
assert HostedLiteAgent(1).checkpoint()['schema'] == 'tuppi.hosted.controller.lite.v1'
references = {'heidi05': (root / 'qualification/heidi-reference.json', 'v3'),
              'nelli11': (root / 'qualification/heidi12-reference.json', 'v4'),
              'nelli15': (root / 'qualification/nelli15-reference.json', 'sym'),
              'nelli16': (root / 'qualification/nelli16-hosted-reference.json', 'sym'),
              'nelli17': (root / 'qualification/nelli17-hosted-reference.json', 'p4'),
              'nelli18': (root / 'qualification/nelli18-hosted-reference.json', 'p4'),
              'nelli20': (root / 'qualification/nelli20-hosted-reference.json', 'a0')}
OPTIONS = {'nelli16': 'c1h_look', 'nelli17': 'c1h_look', 'nelli18': 'c1h_look_sym2', 'nelli20': 'c1h_look_sym2_sooli128'}
# Nelli 2.0's reference adds seeded deals with sooli offers and sooli play to the six lite deals.
CASES = {'nelli20': 10}
SOOLI = {'nelli20': {3, 6}}  # phases its reference must reach: the sooli offer and sooli card play
cards_by_id = {card_to_index(card): card for card in FULL_DECK}
def split(value): return [value & 0xffffffff, value >> 32]
def cursors(agents):
    values = [agent.checkpoint() for agent in agents.values()]
    return [split(item['rng']) + [0] + split(item['gate_rng']) + split(item['belief_rng'])
            + (split(item['look_rng']) if 'look_rng' in item else []) for item in values]
decisions = {}
with trusted_transitions():
    for bot, (reference, network) in references.items():
        cases = [test for test in json.loads(reference.read_text())['cases'] if test['bot'] == bot]
        assert len(cases) == CASES.get(bot, 6), bot
        decisions[bot] = 0
        for test in cases:
            options = OPTIONS.get(bot, 'c1h')
            agents = {seat: HostedLiteAgent(seat, options=options, model=network) for seat in range(4)}
            for agent in agents.values(): agent.set_human_seats(test['humanSeats'])
            state = begin_explicit_deal(create_match(initial_score=MatchScore(*test['score']), initial_dealer=test['dealer'],
                match_ref='heidi-final-image', ruleset_id=RulesetId.PROJECT_TARGET_V3),
                ExplicitDeal(dealer=test['dealer'], hands=tuple(tuple(cards_by_id[card] for card in test['cards'][s*13:(s+1)*13]) for s in range(4))))
            assert cursors(agents) == test['context']
            for index, step in enumerate(test['steps']):
                seat = state.current_actor
                assert seat == step['seat']
                before = agents[seat].checkpoint()
                observation = match_observation_for(state, seat)
                action = agents[seat].choose_action(observation)
                assert action_id(action) == step['action']
                assert cursors(agents) == step['context']
                if index == 12:
                    restored = HostedLiteAgent(seat, options=options, model=network); restored.restore(before)
                    restored.set_human_seats(test['humanSeats'])
                    assert restored.choose_action(observation) == action
                    assert restored.checkpoint() == agents[seat].checkpoint()
                state = apply_match_action(state, action); decisions[bot] += 1
assert 'torch' not in sys.modules
for bot, wanted in SOOLI.items():
    phases = {step['phase'] for test in json.loads(references[bot][0].read_text())['cases'] for step in test['steps'] if 'phase' in step}
    assert wanted <= phases, (bot, phases)
report = {'passed': True, 'cases': {bot: CASES.get(bot, 6) for bot in references}, 'decisions': decisions, 'three_rng_cursors_exact': True,
    'continuation_exact': True, 'default_options': 'off', 'torch_imported': False,
    'reference_sha256': {bot: hashlib.sha256(path.read_bytes()).hexdigest() for bot, (path, _) in references.items()},
    'scope': 'Nelli 1.0 (formerly Heidi 0.5), Nelli 1.1 (VRPO4), Nelli 1.5 (vrpo4sym_v1), hosted Nelli 1.6 (C1H_LOOK, '
             'showing fix off), hosted Nelli 1.7 (C1H_LOOK on P4, fix off), hosted Nelli 1.8 (C1H_LOOK_SYM2 on P4, fix off) '
             'and hosted Nelli 2.0 (C1H_LOOK_SYM2_SOOLI128 on A0, fix off) '
             'fixed final-image parity and continuation, '
             'not human strength or Render capacity'}
(root / 'qualification/heidi-result.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report))
