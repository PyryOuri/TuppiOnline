"""Check the PyTorch-free hosted controller against the published WASM controller.

The compact directory holds three networks (roles 0, 1, 2). --mode 2 (Heidi 1.1, the
default) uses compact-reference.json; --mode 4 (Heidi 1.2, role 2 as the anchor only;
likelihood role 1) uses a reference written by tests/export_compact_reference.mjs --bot heidi12.
--mode 5 (Heidi 1.5, the look-ahead: 64 worlds, PIB4) reads models/compact_sym (role 0 the small
network, role 2 vrpo4sym_v1) and uses compact-reference-heidi15.json (--bot heidi15).
--mode 7 (Heidi 1.6: mode 5 plus the late-trick shortlist and the 256-world re-check) and --mode 8
(Nelli 1.6: Nelli 1.5's C1H plus the 64-world look-ahead in tricks 10-13; nine-word contexts) read
the same directory and use compact-reference-heidi16.json / compact-reference-nelli16.json
(--bot heidi16 / nelli16). --mode 8 with compact-reference-nelli17.json (--bot nelli17) is Nelli 1.7:
the same mode on models/compact_nelli17 (compact_sym with P4 as role 2); the fixture's bot picks the
directory. --mode 8 with compact-reference-nelli18.json (--bot nelli18) is Nelli 1.8: Nelli 1.7 with
root-only Sym2 (CompactController(..., sym=2), tb_configure_sym(2)) on the same directory.
Release of 13 December 2026: --mode 7 with compact-reference-heidi18.json / -heidi20.json (--bot heidi18 / heidi20)
is Heidi 1.8 / 2.0 (tuppi_ai.release20.heidi_controller: mode 7 on models/compact_ha0, A0 as role 2, with Heidi
1.7's searched sooli acceptance and play; Heidi 2.0 also with the broad searches FC / E8A / T13), and --mode 8 with
compact-reference-nelli20.json (--bot nelli20) is Nelli 2.0 (release20.nelli_controller: mode 8, Sym2 and the
sooli searches 128 / 64 on models/compact_ha0). --quick checks only a few roots (the frozen bid, sooli offer,
sooli return and late NOLO roots and the first switch root of each kind), for Heidi 2.0 in the image build
(it is slow at 0.5 CPU)."""
import argparse
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--reference',type=Path,default=Path(__file__).with_name('compact-reference.json'))
p.add_argument('--report',type=Path)
p.add_argument('--require-host-limits',action='store_true')
p.add_argument('--no-torch',action='store_true')
p.add_argument('--mode',type=int,choices=(2,4,5,7,8),default=2,help='2 Heidi 1.1, 4 Heidi 1.2, 5 Heidi 1.5, 7 Heidi 1.6/1.8/2.0, 8 Nelli 1.6/1.7/1.8/2.0')
p.add_argument('--quick',action='store_true',help='a few roots only (frozen bid / sooli / late roots and the first switch root of each kind)')
a=p.parse_args()
limits={}
if a.require_host_limits:
    if sys.platform!='linux':p.error('host check requires Linux cgroup limits')
    cgroup=Path('/sys/fs/cgroup')
    cpu=(cgroup/'cpu.max').read_text().split();memory=(cgroup/'memory.max').read_text().strip()
    if cpu[0]=='max' or int(cpu[0])/int(cpu[1])>0.5 or memory=='max' or int(memory)>512*2**20:
        p.error('host check requires at most 0.5 CPU and 512 MiB')
    limits={'cpu.max':' '.join(cpu),'memory.max':memory,
            'memory.events.before':(cgroup/'memory.events').read_text()}
from tuppi_ai.compact import CompactController, NETWORKS, SYM_DIRECTORY, SYM_NETWORKS, initial_context, model_identity
from tuppi_ai.compact import NELLI17_DIRECTORY, NELLI17_NETWORKS
from tuppi_ai.bridge import action_id, engine_action, obs_from_player_observation
from tuppi_engine import (ExplicitDeal,apply_match_action,begin_explicit_deal,create_match,
                          match_observation_for)
from tuppi_engine.trusted import trusted_transitions
from tuppi_rules import MatchScore,RulesetId
from tuppi_rules.cards import card_from_index

fixture=json.loads(a.reference.read_text())
assert fixture['schema']=='tuppi.hosted.compact_reference.v1'
bots={2:{'heidi10','heidi11'},4:{'heidi12'},5:{'heidi15'},7:{'heidi16','heidi18','heidi20'},8:{'nelli16','nelli17','nelli18','nelli20'}}[a.mode]
sym=a.mode in (5,7,8);words=9 if a.mode==8 else 3
assert all(test['bot'] in bots for test in fixture['cases']),'reference bot and --mode differ'
# Nelli 1.7 (nelli17) is mode 8 on models/compact_nelli17, Nelli 1.8 (nelli18) the same with Sym2;
# one fixture holds one bot.
fixture_bots={test['bot'] for test in fixture['cases']}
release_bots={'heidi18','heidi20','nelli20'}
assert len(fixture_bots)==1 or not fixture_bots&({'nelli17','nelli18'}|release_bots),'one bot per fixture'
p4=fixture_bots<={'nelli17','nelli18'};sym2=2 if fixture_bots=={'nelli18'} else 0
release=fixture_bots<=release_bots
if release:
    # Heidi 1.8 / 2.0 and Nelli 2.0 (release 13 December 2026) on models/compact_ha0 with the product settings.
    from tuppi_ai import release20
    from tuppi_ai.compact import HA0_DIRECTORY, HA0_NETWORKS
    (bot,)=fixture_bots
    directory,networks=HA0_DIRECTORY,HA0_NETWORKS
    controller=release20.nelli_controller() if bot=='nelli20' else release20.heidi_controller(bot)
    sym2=controller.sym
    settings={'sooli_search':controller.sooli_search,'sooli_play':controller.sooli_play,'early_search':controller.early_search,
              'early_search8':controller.early_search8,'early_search13':controller.early_search13}
    assert controller.sooli_search and controller.sooli_play and (controller.early_search is not None)==(bot=='heidi20')
else:
    directory,networks=(NELLI17_DIRECTORY,NELLI17_NETWORKS) if p4 else (SYM_DIRECTORY,SYM_NETWORKS)
    controller=CompactController(directory,mode=a.mode,sym=sym2) if p4 else CompactController(mode=a.mode)
    settings={}
rows=[];phases=set()
cases=fixture['cases']
if a.quick:
    kinds=set()
    def first_of_kind(test):
        kind=test.get('kind') or ''
        if not kind.endswith('-switch') or kind in kinds:return False
        kinds.add(kind);return True
    cases=[t for t in cases if t['name'] in ('bid-forehand-w1024','sooli-3','sooli-5','nolo-late') or first_of_kind(t)]
assert controller.mode==a.mode
# Every file of the three-network directory is hashed into the identity (roles 0, 1, 2 and equity);
# modes 5, 7 and 8 read their own directory (models/compact_sym), never the networks of modes 2 and 4.
identity=model_identity(directory,networks) if sym else model_identity()
assert [r['file'] for r in identity['manifest']['models']]==[n[1] for n in (networks if sym else NETWORKS)]
if a.mode==8:
    # Nelli 1.6's reference starts its frozen roots (those without a 'trick': not taken from a
    # whole deal) from the browser's configured cursors: they must be the hosted initial contexts,
    # the ones a new hosted Nelli 1.6 seat starts from.
    starts=[t['expected']['before'] for t in fixture['cases'] if 'trick' not in t]
    assert starts and all(start==[initial_context(seat,8) for seat in range(4)] for start in starts),'nelli16/17/18 initial contexts'
assert all(len(row)==words for t in fixture['cases'] for key in ('before','after') for row in t['expected'][key])
assert identity['sha256']==controller.model_sha256
assert [record['role'] for record in identity['manifest']['models']]==[0,1,2]
try:
    with trusted_transitions():
        for test in cases:
            cards=[card_from_index(i) for i in test['cards']]
            state=begin_explicit_deal(create_match(initial_score=MatchScore(*test['score']),
                initial_dealer=test['dealer'],match_ref='compact-'+test['name'],
                ruleset_id=RulesetId.PROJECT_TARGET_V3),
                ExplicitDeal(dealer=test['dealer'],hands=tuple(tuple(cards[s*13:(s+1)*13]) for s in range(4))))
            for action in test.get('prefix',[]):
                state=apply_match_action(state,engine_action(action,state.current_actor))
            observation=match_observation_for(state,state.current_actor)
            expected=test['expected'];seat=state.current_actor
            native=obs_from_player_observation(observation)
            assert hashlib.sha256(bytes(native)).hexdigest()==expected['observation'],test['name']+' observation'
            ids=[action_id(v) for v in observation.legal_actions]
            if len(ids)>1:
                invalid=(ctypes.c_int32*len(ids))(*([ids[0]]*len(ids)))
                before=[controller.lib.tb_context(seat,f) for f in range(words)]
                assert controller.lib.tb_choose_observation(ctypes.byref(native),invalid,len(ids))==-2
                assert before==[controller.lib.tb_context(seat,f) for f in range(words)]
            started,cpu=time.perf_counter(),time.process_time()
            action,context,values=controller.choose(observation,expected['before'][seat],test['humanSeats'])
            elapsed,used=time.perf_counter()-started,time.process_time()-cpu
            assert action_id(action)==expected['action'],test['name']+' action'
            assert context==expected['after'][seat],test['name']+' cursor'
            wanted={int(k):v for k,v in expected['values'].items()}
            assert values.keys()==wanted.keys(),test['name']+' actions priced'
            error=max((abs(values[k]-wanted[k]) for k in values),default=0.0)
            # Both modes: mode 4 (anchor only) scores with mode 2's networks and measured 0.0 on
            # every root with the macOS default, --blas and --portable builds (23 October 2026).
            assert error<=2e-6,(test['name'],error)
            # Repeating a restored cursor after other seats/roots must be exact.
            if test['name'] in ('nolo-late','sooli-5'):
                again=controller.choose(observation,expected['before'][seat],test['humanSeats'])
                assert again==(action,context,values),test['name']+' repeat'
            phases.add(test['phase'])
            row={'name':test['name'],'phase':test['phase'],'action':action_id(action),
                 'context':context,'wall_s':elapsed,'cpu_s':used,'max_value_error':error,
                 **({'trick':test['trick'],'switched':test.get('switched')} if 'trick' in test else {}),
                 **({'kind':test['kind']} if 'kind' in test else {})}
            rows.append(row);print(json.dumps(row),flush=True)
finally:
    controller.close()
assert phases=={0,1,3,4,5,6} or (a.quick and phases>={0,1,3,5}),phases
assert 'torch' not in sys.modules
if a.no_torch:assert importlib.util.find_spec('torch') is None
if limits:
    limits['memory.events.after']=(cgroup/'memory.events').read_text()
    assert limits['memory.events.before']==limits['memory.events.after']
    limits['memory.peak']=(cgroup/'memory.peak').read_text().strip()
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
result={'passed':True,'mode':a.mode,'sym':sym2,'quick':a.quick,'settings':settings,'directory':directory.name if sym else 'compact','worlds':64 if sym else 1024,'inference':4 if sym else 8,'cases':rows,'phases':sorted(phases),
        'reference_sha256':hashlib.sha256(a.reference.read_bytes()).hexdigest(),
        'models_sha256':controller.model_sha256,'models':[{'role':r['role'],'file':r['file'],'sha256':r['sha256']}
            for r in identity['manifest']['models']],'reference_bots':sorted(bots&{t['bot'] for t in fixture['cases']}),'torch_imported':False,
        'peak_rss_bytes':peak if sys.platform=='darwin' else peak*1024,'host_limits':limits,
        'scope':'Frozen synthetic root parity and cost; not match strength or provider capacity'}
if a.report:a.report.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
