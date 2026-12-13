"""Exercise the production spawned-worker protocol, including a fresh worker.

--mode 2 (default) is Heidi 1.1 with compact-reference.json; --mode 4 is Heidi 1.2
(HostedHeidiAgent(seat, mode=4)) with compact-reference-heidi12.json; --mode 5 is Heidi 1.5
(mode 5, models/compact_sym) with compact-reference-heidi15.json; --mode 7 is Heidi 1.6
(HostedHeidiAgent(seat, mode=7), the same worker) with compact-reference-heidi16.json. Hosted Nelli 1.6 is
a lite bot of the server process (qualify_heidi.py), not a compact-worker bot. The fresh-worker repeat
(shutdown(); warm()) is the restart check: a saved context continues exactly on a new worker.
Release of 13 December 2026: --mode 7 --profile heidi18 / heidi20 is Heidi 1.8 / 2.0
(HostedHeidiAgent(seat, mode=7, profile=...) on models/compact_ha0: Heidi 1.8 in the main compact worker,
Heidi 2.0 in its own lazily started worker) with compact-reference-heidi18.json / -heidi20.json. For heidi20 the
main worker then answers every switch root as Heidi 1.8 (a heidi18 agent), and the fresh-worker repeat
(shutdown(); warm(); the next Heidi 2.0 decision starts its worker again) is a broad-search switch root. --quick checks the frozen bid / sooli / late roots and the first switch root of
each kind only (Heidi 2.0 is slow at 0.5 CPU)."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

from tuppi_ai.bridge import action_id,engine_action
from tuppi_engine import (ExplicitDeal,apply_match_action,begin_explicit_deal,create_match,match_observation_for)
from tuppi_engine.trusted import trusted_transitions
from tuppi_rules import MatchScore,RulesetId
from tuppi_rules.cards import card_from_index
from tuppi_server.hosted_bot import HostedHeidiAgent,shutdown,warm


def observation_for(test):
    cards=[card_from_index(i) for i in test['cards']]
    state=begin_explicit_deal(create_match(initial_score=MatchScore(*test['score']),
        initial_dealer=test['dealer'],match_ref='worker-'+test['name'],ruleset_id=RulesetId.PROJECT_TARGET_V3),
        ExplicitDeal(dealer=test['dealer'],hands=tuple(tuple(cards[s*13:(s+1)*13]) for s in range(4))))
    with trusted_transitions():
        for action in test.get('prefix',[]):state=apply_match_action(state,engine_action(action,state.current_actor))
    return match_observation_for(state,state.current_actor)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path(__file__).with_name('compact-reference.json'))
    p.add_argument('--report',type=Path)
    p.add_argument('--no-torch',action='store_true')
    p.add_argument('--require-host-limits',action='store_true')
    p.add_argument('--mode',type=int,choices=(2,4,5,7),default=2,help='2 Heidi 1.1, 4 Heidi 1.2, 5 Heidi 1.5, 7 Heidi 1.6/1.8/2.0')
    p.add_argument('--profile',choices=('heidi18','heidi20'),help='mode 7: Heidi 1.8 / 2.0 (release 13 December 2026)')
    p.add_argument('--quick',action='store_true',help='frozen bid / sooli / late roots and the first switch root of each kind')
    a=p.parse_args();fixture=json.loads(a.reference.read_text());rows=[]
    if a.profile and a.mode!=7:p.error('--profile needs --mode 7')
    bots={a.profile} if a.profile else {2:{'heidi10','heidi11'},4:{'heidi12'},5:{'heidi15'},7:{'heidi16'}}[a.mode]
    agent_for=(lambda seat,profile=a.profile:HostedHeidiAgent(seat,mode=7,profile=profile)) if a.profile else (lambda seat:HostedHeidiAgent(seat,mode=a.mode))
    cases=fixture['cases']
    if a.quick:
        kinds=set()
        def first_of_kind(test):
            kind=test.get('kind') or ''
            if not kind.endswith('-switch') or kind in kinds:return False
            kinds.add(kind);return True
        cases=[t for t in cases if t['name'] in ('bid-forehand-w1024','sooli-3','sooli-5','nolo-late') or first_of_kind(t)]
    words=3
    assert all(test['bot'] in bots for test in fixture['cases']),'reference bot and --mode / --profile differ'
    limits={}
    if a.require_host_limits:
        if sys.platform!='linux':p.error('host check requires Linux cgroup limits')
        cgroup=Path('/sys/fs/cgroup');cpu=(cgroup/'cpu.max').read_text().split()
        memory=(cgroup/'memory.max').read_text().strip()
        if cpu[0]=='max' or int(cpu[0])/int(cpu[1])>0.5 or memory=='max' or int(memory)>512*2**20:
            p.error('host check requires at most 0.5 CPU and 512 MiB')
        limits={'cpu.max':' '.join(cpu),'memory.max':memory,'memory.swap.max':(cgroup/'memory.swap.max').read_text().strip()}
        assert limits['memory.swap.max']=='0'
    try:
        warm()
        for test in cases:
            obs=observation_for(test);expected=test['expected']
            agent=agent_for(obs.observing_seat)
            assert len(agent.context)==words
            saved={**agent.checkpoint(),'context':expected['before'][agent.seat]}
            agent.restore(saved);agent.set_human_seats(test['humanSeats'])
            assert action_id(agent.choose_action(obs))==expected['action'],test['name']
            assert agent.context==expected['after'][agent.seat],test['name']+' cursor'
            rows.append({'name':test['name'],**agent.last_stats})
        switched=[test for test in cases if test.get('switched')]
        predecessor_rows=[]
        if a.profile=='heidi20':
            # A Heidi 1.8 agent (main worker) answers Heidi 2.0's switch roots as Heidi 1.8.
            for test in switched:
                obs=observation_for(test);agent=agent_for(obs.observing_seat,'heidi18')
                agent.restore({**agent.checkpoint(),'context':test['expected']['before'][agent.seat]});agent.set_human_seats(test['humanSeats'])
                assert action_id(agent.choose_action(obs))==test['previousAction'],test['name']+' heidi18 (main worker)'
                predecessor_rows.append(test['name'])
        shutdown();warm()
        test=(switched or cases)[0];obs=observation_for(test);agent=agent_for(obs.observing_seat)
        agent.restore({**agent.checkpoint(),'context':test['expected']['before'][agent.seat]})
        agent.set_human_seats(test['humanSeats'])
        assert action_id(agent.choose_action(obs))==test['expected']['action']
        assert agent.context==test['expected']['after'][agent.seat]
        assert 'torch' not in sys.modules
        if a.no_torch:assert importlib.util.find_spec('torch') is None
        report={'passed':True,'mode':a.mode,'profile':a.profile,'quick':a.quick,'worker_requests':len(rows)+len(predecessor_rows)+1,
                'fresh_worker_repeat':True,'fresh_worker_root':test['name'],'heidi18_on_heidi20_switch_roots':predecessor_rows,'cases':rows,
                'worlds':64 if a.mode>=5 else 1024,'inference':4 if a.mode>=5 else 8,'torch_imported':False,'host_limits':limits,
                'checkpoint_schema':agent.checkpoint()['schema'],'context_words':words}
        if limits:
            limits['memory.peak']=(cgroup/'memory.peak').read_text().strip()
            limits['memory.events']=(cgroup/'memory.events').read_text()
            assert 'oom_kill 0' in limits['memory.events']
        if a.report:a.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
    finally:shutdown()


if __name__=='__main__':main()
