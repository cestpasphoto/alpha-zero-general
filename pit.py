#!/usr/bin/env python3
import itertools
import os.path
import subprocess
from math import inf

import numpy as np

import Arena
from MCTS import MCTS
from utils import *
from GameSwitcher import import_game, class_names_dict

"""
use this script to play any two agents against each other, or play manually with
any agent.
"""

game = None
_loaded = {}   # player_id -> (net, args stored in its checkpoint), for the network players of the current pit
_sources = {}  # player_id -> where its search profile comes from (pits without --strict)


# Per-side EVAL overrides. --strict pins ONE profile on both players and refuses
# any difference. Experiments ABOUT the search profile (sims, cpuct, fpu,
# universes) need a deliberately asymmetric pit: opt-in via --asymmetric,
# labelled in the report. A side-specific value overrides the shared one.
_SIDE_KEYS = {'m': 'numMCTSSims', 'c': 'cpuct', 'f': 'fpu', 'u': 'universes'}


def _checkpoint_game(path):
	"""'game' key of a .pt (a folder stands for its best.pt); None if unknown or old format."""
	from torch import load as torch_load
	p = _resolve_player_path(path)
	if not os.path.isfile(p):
		return None
	try:
		g = torch_load(p, map_location='cpu', weights_only=True).get('game')
		return g if isinstance(g, str) and g else None
	except Exception:
		return None


def resolve_game(args, paths):
	"""args.game as given on the command line, otherwise read from the checkpoints (they must agree)."""
	found = {}
	for p in paths:
		g = _checkpoint_game(p)
		if g:
			found.setdefault(g, p)
	if args.game:
		for g, p in found.items():
			if g != args.game:
				print(f'[WARNING] {p} was saved by game "{g}" but this pit runs "{args.game}"')
		return
	if len(found) != 1:
		raise SystemExit('[FATAL] cannot tell the game from the checkpoints '
		                 + (f'(they disagree: {found})' if found else '(none is a new-format file with a game name; '
		                                                              'old-format files must be converted)')
		                 + ': give it explicitly, e.g. pit.py splendor a.pt b.pt')
	args.game = next(iter(found))


def _per_side(args, player_id, letter, fallback):
	v = getattr(args, f'{letter}{player_id + 1}', None)
	return v if v is not None else fallback


def _any_per_side(args):
	return any(getattr(args, f'{l}{i}', None) is not None for l in _SIDE_KEYS for i in (1, 2))


_SHORT = {'numMCTSSims': 'm', 'cpuct': 'c', 'fpu': 'f', 'universes': 'u'}   # fpu_root (0) is not shown


def _short_path(p):
	d = os.path.basename(os.path.dirname(p))
	return f'{d}/{os.path.basename(p)}' if d else p


def _knob(k, v):
	"""'c0.8', 'm800', 'u1'."""
	return f'{_SHORT[k]}{v:g}' if isinstance(v, float) else f'{_SHORT[k]}{v}'


def _profile_text(m1, m2):
	"""'m800 f0.1 u1 · P1: c0.8 · P2: c1.25': common search keys, then per-side differences. The keys --strict
	pins on both sides (PCR, forced playouts, ...) are not shown."""
	common = [_knob(k, m1[k]) for k in _SHORT if m1.get(k) == m2.get(k)]
	diff1 = [_knob(k, m1[k]) for k in _SHORT if m1.get(k) != m2.get(k)]
	diff2 = [_knob(k, m2[k]) for k in _SHORT if m1.get(k) != m2.get(k)]
	text = ' '.join(common)
	if diff1:
		text += f' · P1: {" ".join(diff1)} · P2: {" ".join(diff2)}'
	return text


def _players_text(m1, m2):
	"""Pits without --strict, 'm800 c1.25 u1 - P1 f0.3 (eval) - P2 f0.1 (args)': common search keys, then what
	differs and where each profile comes from. None for a non-network player."""
	nets = [(i, m) for i, m in enumerate((m1, m2)) if m is not None]
	if len(nets) == 1:
		i, m = nets[0]
		return f'P{i + 1} {" ".join(_knob(k, m[k]) for k in _SHORT)} ({_sources[i]})'
	parts = [' '.join(_knob(k, m1[k]) for k in _SHORT if m1[k] == m2[k])]
	for i, m in nets:
		diff = [_knob(k, m[k]) for k in _SHORT if m1[k] != m2[k]]
		parts.append(f'{" ".join([f"P{i + 1}"] + diff)} ({_sources[i]})')
	return ' - '.join(p for p in parts if p)


def _eval_temperature(n):
	"""Temperature of every pit, strict or not: 0.5 -> 0, half-life 4 plies (the one tune_eval.py tunes with)."""
	return 0.5 * (0.5 ** (n / 4.0))


def _mcts_player_factory(net, mcts_args, temp_for_game):
	# Arena calls the factory once per seat for hidden-info games: fresh tree
	# per call, net weights shared
	def make_player():
		mcts = MCTS(game, net, mcts_args)
		def player(x, n):
			probs = mcts.getActionProb(x, temp=temp_for_game(n), force_full_search=True)[0]
			return int(np.random.choice(len(probs), p=probs))
		return player
	return make_player


def _half_life(additional_keys):
	"""temperature[3] stored in a checkpoint (self-play half-life of the temperature), 10 for older files."""
	return abs((additional_keys.get('temperature', [])[3:4] or [10])[0])


def _opening_sampler(net):
	"""Opening move drawn from the raw policy of the net (no search), at temperature 1."""
	hidden = hasattr(game, 'getObservation')

	def sample(canonical_board, valids):
		x = game.getObservation(canonical_board, 0) if hidden else canonical_board
		pi, _ = net.predict(x, valids)
		p = np.asarray(pi, dtype=np.float64) * np.asarray(valids, dtype=np.float64)
		if p.sum() <= 0:
			p = np.asarray(valids, dtype=np.float64)
		return int(np.random.choice(len(p), p=p / p.sum()))
	return sample


def create_player(name, args, player_id):
	global game
	global NNet
	global players
	if game is None:
		Game, NNet, players, NUMBER_PLAYERS = import_game(args.game)
		game = Game()
	# Every branch returns a FACTORY (zero-arg callable returning a fresh player
	# function): Arena calls it once per seat for hidden-info games, so seats
	# never share one MCTS tree.
	if name == 'random':
		return (lambda: players.RandomPlayer(game).play), None
	if name == 'greedy':
		return (lambda: players.GreedyPlayer(game).play), None
	if name == 'human':
		return (lambda: players.HumanPlayer(game).play), None

	# set default values but will be overloaded when loading checkpoint
	from torch import load as torch_load
	from GenericNNetWrapper import checkpoint_version
	ckpt = torch_load(name, map_location='cpu', weights_only=False)
	checkpoint_version(ckpt)   # raises a clear error on an old-format file (convert_checkpoint.py)
	# the net is rebuilt with the nn_args it was trained with (including any --nn-opt key)
	nn_args = dict(lr=None, dropout=0., epochs=None, batch_size=None, learn_rate=None, no_compression=False, q_weight=0.)
	nn_args.update(ckpt['nn_args'])
	del ckpt
	net = NNet(game, nn_args)
	cpt_dir, cpt_file = os.path.split(name)
	checkpoint = net.load_checkpoint(cpt_dir, cpt_file)
	additional_keys = checkpoint.get('args', {})   # the Coach's args stored in the file (training profile)
	ckpt_eval = checkpoint.get('eval')             # play profile written by tune_eval.py (optional)
	del checkpoint
	_loaded[player_id] = (net, additional_keys)

	cpuct = additional_keys.get('cpuct')
	cpuct = float(cpuct[0]) if isinstance(cpuct, list) else cpuct
	strict = getattr(args, 'strict', False)

	if strict:
		# A single EVAL profile, applied to BOTH players, never inherited from the
		# checkpoint: otherwise net strength and search settings get confounded.
		# Per-side overrides require --asymmetric, checked in play().
		sims = _per_side(args, player_id, 'm', args.numMCTSSims)
		if not sims:
			raise SystemExit('[FATAL] --strict requires an explicit -m/--numMCTSSims '
			                 '(or -m1 and -m2 for an asymmetric pit)')
		mcts_args = dotdict({
			'numMCTSSims'      : sims,
			'cpuct'            : _per_side(args, player_id, 'c', args.cpuct if args.cpuct else 1.0),
			'fpu'              : _per_side(args, player_id, 'f', args.fpu if getattr(args, 'fpu', None) is not None else 0.1),
			'fpu_root'         : 0.0,
			'universes'        : _per_side(args, player_id, 'u', args.universes if getattr(args, 'universes', None) is not None else additional_keys.get('universes', 1)),
			'prob_fullMCTS'    : 1.,      # PCR off in eval
			'forced_playouts'  : False,   # training tool
			'forced_playouts_k': 1.5,
			'no_mem_optim'     : False,
		})
		return _mcts_player_factory(net, mcts_args, _eval_temperature), mcts_args

	# Without --strict, each player takes: command line > 'eval' profile of its checkpoint (tune_eval.py) >
	# training args stored in the checkpoint > hard-coded default. Each side keeps its own budget.
	profile = ckpt_eval if isinstance(ckpt_eval, dict) else {}
	stored = dict(additional_keys, cpuct=cpuct)
	stored.update({k: v for k, v in profile.items() if k in _SHORT or k == 'fpu_root'})

	def pick(cli, key, default):
		if cli is not None:
			return cli
		v = stored.get(key)
		return default if v is None else v

	cli = {
		'numMCTSSims': _per_side(args, player_id, 'm', args.numMCTSSims) or None,
		'cpuct'      : _per_side(args, player_id, 'c', args.cpuct or None),
		'fpu'        : _per_side(args, player_id, 'f', getattr(args, 'fpu', None)),
		'universes'  : _per_side(args, player_id, 'u', getattr(args, 'universes', None)),
	}

	# warn about a silent fallback to the default sim count
	if cli['numMCTSSims'] is None and stored.get('numMCTSSims') is None:
		print(f"[EVAL WARNING] {name}: numMCTSSims missing from checkpoint, falling back to 100. "
		      f"Pass -m explicitly to avoid a silent sim-count mismatch.")

	fpu_root = stored.get('fpu_root', stored.get('fpu'))   # a file without fpu_root uses its fpu at the root too
	mcts_args = dotdict({
		'numMCTSSims'     : pick(cli['numMCTSSims'], 'numMCTSSims', 100),
		'fpu'             : pick(cli['fpu'], 'fpu', 0.1),
		'fpu_root'        : cli['fpu'] if cli['fpu'] is not None else (0.0 if fpu_root is None else fpu_root),   # -f sets both
		'universes'       : pick(cli['universes'], 'universes', 1),
		'cpuct'           : pick(cli['cpuct'], 'cpuct', None),
		'prob_fullMCTS'   : 1.,
		'forced_playouts' : False,
		'forced_playouts_k': additional_keys.get('forced_playouts_k', 1.5),
		'no_mem_optim'    : False,
	})

	# options typed on the command line, as typed: -m (both players) or --m1 / --m2 (one side)
	forced = [f'--{l}{player_id + 1}' if getattr(args, f'{l}{player_id + 1}', None) is not None else f'-{l}'
	          for l, k in _SIDE_KEYS.items() if cli[k] is not None]
	_sources[player_id] = ', '.join(['eval' if profile else 'args'] + ([' '.join(forced)] if forced else []))

	return _mcts_player_factory(net, mcts_args, _eval_temperature), mcts_args


def _resolve_player_path(p):
	# A folder stands for its best.pt, the last checkpoint accepted by the arena
	return os.path.join(p, 'best.pt') if os.path.isdir(p) else p


def _report_decision(result, args, p1_name, p2_name, diffs=None):
	"""
	Decision-grade report: score, z-score, Elo point estimate and 95% CI. A null
	result is reported as 'not detectable at the sprint resolution', never as
	'no effect'.
	"""
	import math
	oneWon, twoWon, draws = result
	n = oneWon + twoWon + draws
	if n == 0:
		print('[REPORT] no game played')
		return
	s = (oneWon + 0.5 * draws) / n
	# Sample variance of per-game outcomes in {1, 0.5, 0}, draws counted as 1/2
	var = (oneWon * (1 - s) ** 2 + draws * (0.5 - s) ** 2 + twoWon * (0 - s) ** 2) / n
	se = math.sqrt(var / n) if var > 0 else 0.0
	if se > 0:
		z = (s - 0.5) / se
	else:   # every game won (or lost, or drawn): no variance
		z = math.inf if s > 0.5 else (-math.inf if s < 0.5 else 0.0)

	def to_elo(x):
		x = min(max(x, 1e-6), 1 - 1e-6)
		return 400 * math.log10(x / (1 - x))

	elo = to_elo(s)
	lo, hi = (to_elo(s - 1.96 * se), to_elo(s + 1.96 * se)) if se > 0 else (float('-nan'), float('nan'))

	# one-sided, alpha=5%; 'not detectable' is not 'no effect': the true gap lies within the CI
	verdict = 'P1 > P2' if z >= 1.645 else ('P2 > P1' if z <= -1.645 else 'not detectable')
	size = f' · n={n} below the decision size (400 games, +-34 Elo)' if n < 400 else ''
	print('=' * 72)
	if diffs:   # asymmetric pit: recall the knobs that differ, e.g. 'RESULT  run/final.pt · c0.8  vs  c1.25'
		k1 = ' '.join(_knob(k, v1) for k, (v1, v2) in diffs.items() if k in _SHORT)
		k2 = ' '.join(_knob(k, v2) for k, (v1, v2) in diffs.items() if k in _SHORT)
		same_net = os.path.realpath(p1_name) == os.path.realpath(p2_name)
		print(f'RESULT  {_short_path(p1_name)} · {k1}  vs  ' + (k2 if same_net else f'{_short_path(p2_name)} · {k2}'))
	else:
		print(f'RESULT  {_short_path(p1_name)}  vs  {_short_path(p2_name)}')
	print(f'  {oneWon}-{twoWon} ({draws} draws)   n={n}   score={s:.3f}   z={z:+.2f}')
	print(f'  Elo {elo:+.0f} [{lo:+.0f} ; {hi:+.0f}] · {verdict}{size}')
	if diffs and os.path.realpath(p1_name) != os.path.realpath(p2_name):
		print('  [!] DIFFERENT checkpoints AND different profiles: two factors at once, not attributable.')
	print('=' * 72)


def play(args):
	players = [_resolve_player_path(p) for p in args.players]
	# create_player also returns the resolved MCTS args (None for baselines)
	_loaded.clear()
	_sources.clear()
	(player1, m1), (player2, m2) = create_player(players[0], args, 0), create_player(players[1], args, 1)
	openings = None
	if getattr(args, 'openings', False):
		if len(_loaded) != 2:
			raise SystemExit('[FATAL] --openings needs two network players')
		if args.state:
			raise SystemExit('[FATAL] --openings and --state are exclusive')
		half_lives = [_half_life(_loaded[k][1]) for k in (0, 1)]
		n_plies = max(1, int(half_lives[1]) // 2)
		if half_lives[0] != half_lives[1]:
			print(f'[WARNING] temperature half-lives differ (P1 {half_lives[0]}, P2 {half_lives[1]}): '
			      f'opening length taken from P2')
		if args.num_games % 4:
			args.num_games += 4 - args.num_games % 4
			print(f'[i] --openings plays games by 4 (2 openings x 2 seatings): n raised to {args.num_games}')
		openings = (n_plies, _opening_sampler(_loaded[0][0]), _opening_sampler(_loaded[1][0]))
		print(f'OPENINGS: {n_plies} plies (temperature[3] // 2 of P2) drawn from the raw policy of P1 and P2 in '
		      f'turn, each opening played twice with the seats swapped')
	strict = getattr(args, 'strict', False)
	diffs = {}
	if m1 is not None and m2 is not None:
		diffs = {k: (m1[k], m2[k]) for k in m1 if k in m2 and m1[k] != m2[k]}
	header = f'{_short_path(players[0])} vs {_short_path(players[1])}'
	if strict and m1 is not None and m2 is not None:
		if diffs and not getattr(args, 'asymmetric', False):
			raise SystemExit('[FATAL] EVAL profiles differ between players - comparison is not decisional.\n'
			                 f'        differing keys: {diffs}\n'
			                 '        If the difference IS the experiment (search budget, universes...),\n'
			                 '        re-run with --asymmetric to declare it explicitly.')
		header += ' · strict'
		if diffs:
			same_net = os.path.realpath(players[0]) == os.path.realpath(players[1])
			header += ' · ASYMMETRIC' + (' (same checkpoint)' if same_net else ' (DIFFERENT checkpoints!)')
	print(header)
	if strict and m1 is not None and m2 is not None:
		print(f'EVAL {_profile_text(m1, m2)}')
	else:   # without --strict: the profiles on one line, then the budget warning
		if m1 is not None or m2 is not None:
			print(f'EVAL {_players_text(m1, m2)}')
		if m1 is not None and m2 is not None and m1.numMCTSSims != m2.numMCTSSims:
			print(f"[EVAL WARNING] sim-count mismatch: P1={m1.numMCTSSims} vs P2={m2.numMCTSSims}. "
			      f"This pit does not measure network strength alone. Pin -m for equal budgets.")
	human = 'human' in players
	arena = Arena.Arena(player1, player2, game, display=game.printBoard, openings=openings)
	result = arena.playGames(args.num_games, initial_state=args.state, verbose=args.display or human)

	if getattr(args, 'strict', False):
		_report_decision(result, args, players[0], players[1], diffs)

	return result


def play_age(args):
	players = subprocess.check_output(
		['find', args.compare, '-name', 'best.pt', '-mmin', '-' + str(args.compare_age * 60)])
	players = players.decode('utf-8').strip().split('\n')
	print(players)
	resolve_game(args, players)
	list_tasks = list(itertools.combinations(players, 2))
	plays(list_tasks, args)


def plays(list_tasks, args, callback_results=None):
	import math
	import time
	n = len(list_tasks)
	nb_tasks_per_thread = math.ceil(n / args.max_compare_threads)
	nb_threads = math.ceil(n / nb_tasks_per_thread)
	if nb_threads > 1:
		current_threads_list = subprocess.check_output(['ps', 'ax', '-o', 'command']).decode('utf-8').split('\n')
		idx_thread = sum([1 for t in current_threads_list if 'pit.py' in t]) - 1
		if idx_thread == 0:
			print(f'\t{n} pits to do, splitted in {nb_tasks_per_thread} tasks * {nb_threads} threads')
		if idx_thread < nb_threads - 1:
			print(f'\tPlease call same script {nb_threads - 1 - idx_thread} time(s) more in other console')
		elif idx_thread >= nb_threads:
			print(f'I already have enough processes, exiting current one')
			exit()
	else:
		idx_thread = 0
		if n > 1:
			print(f'\t{n} pits to do')

	last_kbd_interrupt = 0.
	for (p1, p2) in list_tasks[idx_thread::nb_threads]:
		args.players = [p1, p2]
		try:
			game_results = play(args)

		except KeyboardInterrupt:
			now = time.time()
			if now - last_kbd_interrupt < 10:
				exit(0)
			last_kbd_interrupt = now
			print('Skipping this pit (hit CRTL-C once more to stop all)')
		else:
			if callback_results:
				callback_results(p1, p2, game_results, args)


def play_several_files(args):
	players = args.players[:]  # Copy, because it will be overwritten by plays()
	list_tasks = []
	if args.reference:
		list_tasks += list(itertools.product(args.players, args.reference))
	if not args.vs_ref_only:
		list_tasks += list(itertools.combinations(args.players, 2))

	worst_games = {}

	def show_worst_game(p1, p2, result, _):
		worst_games[p1] = min(result[0], worst_games.get(p1, inf))
		worst_games[p2] = min(result[1], worst_games.get(p2, inf))

	plays(list_tasks, args, callback_results=show_worst_game)
	if len(players) > 3:
		for name, worst_game in worst_games.items():
			print(f'{name:<40}: {worst_game}')


def profiling(args):
	import cProfile, pstats

	args.num_games = 4
	profiler = cProfile.Profile()
	print('\nstart profiling')
	profiler.enable()

	# Core of the training
	print(play(args))

	# debrief
	profiler.disable()
	profiler.dump_stats('execution.prof')
	pstats.Stats(profiler).sort_stats('cumtime').print_stats(20)
	print()
	pstats.Stats(profiler).sort_stats('tottime').print_stats(10)


def main():
	import argparse
	parser = argparse.ArgumentParser(description='tester')  

	parser.add_argument('--num-games'          , '-n' , action='store', default=30   , type=int  , help='')
	parser.add_argument('--profile'                   , action='store_true', help='enable profiling')
	parser.add_argument('--display'                   , action='store_true', help='display')
	parser.add_argument('--state'              , '-s' , action='store', default="", type=str, help='State to load')

	parser.add_argument('--numMCTSSims'        , '-m' , action='store', default=None, type=int  , help='Number of games moves for MCTS to simulate.')
	parser.add_argument('--cpuct'              , '-c' , action='store', default=None, type=float, help='cpuct value')
	parser.add_argument('--fpu'                , '-f' , action='store', default=None, type=float, help='Value for FPU (first play urgency)')
	parser.add_argument('--strict'             , '-S' , action='store_true', help='Decision-grade pit: pin the EVAL profile on BOTH players (no search profile inherited from checkpoints, \'eval\' key ignored; universes excepted), require an explicit -m, PCR/FP/Dirichlet off, explicit eval temperature. Use this for every comparison meant to be decisional.')
	parser.add_argument('--universes'          , '-u' , action='store', default=None, type=int  , choices=range(9), help='Override universes for both players (default: value stored in checkpoint). u<=1 = ONE fixed chance seed; u>=2 cycles u fixed seeds')
	parser.add_argument('--openings'                  , action='store_true', help='Deterministic games with few distinct games: start each game after temperature[3]//2 plies drawn from the raw policy of P1 or P2 in turn, each opening played twice with seats swapped (n rounded up to a multiple of 4)')

	# Per-side EVAL overrides, see _SIDE_KEYS
	side = parser.add_argument_group('asymmetric pit (search-profile experiments)')
	side.add_argument('--asymmetric'    , '-Y' , action='store_true', help='Allow the two sides to run different EVAL profiles. Without it, --strict aborts on any difference.')
	side.add_argument('--m1'                   , action='store', default=None, type=int  , help='numMCTSSims for player 1 only')
	side.add_argument('--m2'                   , action='store', default=None, type=int  , help='numMCTSSims for player 2 only')
	side.add_argument('--c1'                   , action='store', default=None, type=float, help='cpuct for player 1 only')
	side.add_argument('--c2'                   , action='store', default=None, type=float, help='cpuct for player 2 only')
	side.add_argument('--f1'                   , action='store', default=None, type=float, help='fpu for player 1 only')
	side.add_argument('--f2'                   , action='store', default=None, type=float, help='fpu for player 2 only')
	side.add_argument('--u1'                   , action='store', default=None, type=int  , choices=range(9), help='universes for player 1 only')
	side.add_argument('--u2'                   , action='store', default=None, type=int  , choices=range(9), help='universes for player 2 only')

	parser.add_argument('game'                        , action='store', nargs='?', default=None, help='The name of the game to play (optional: read from the checkpoints)')
	parser.add_argument('players'                     , metavar='player', nargs='*', help='list of players to test (either file, or "human" or "random")')
	parser.add_argument('--reference'          , '-r' , metavar='ref'   , nargs='*', help='list of reference players')
	parser.add_argument('--vs-ref-only'        , '-z' , action='store_true', help='Use this option to prevent games between players, only players vs references')

	parser.add_argument('--compare'            , '-C' , action='store', default='../results', help='Compare all best.pt located in the specified folders')
	parser.add_argument('--compare-age'        , '-A' , action='store', default=None        , help='Maximum age (in hour) of best.pt to be compared', type=int)
	parser.add_argument('--max-compare-threads', '-T' , action='store', default=1           , help='No of threads to run comparison on', type=int)

	args = parser.parse_args()

	# the game name is optional: when the first positional is not a game, it is a player
	if args.game and args.game not in class_names_dict:
		if os.path.exists(args.game) or args.game in ('random', 'greedy', 'human'):
			args.players.insert(0, args.game)
			args.game = None
		else:
			raise SystemExit(f'[FATAL] "{args.game}" is neither a game ({", ".join(class_names_dict)}) nor a player')
	if not args.compare_age:   # with --compare-age the players are only known once found, see play_age()
		resolve_game(args, args.players + (args.reference or []))

	if _any_per_side(args) and not args.asymmetric:
		raise SystemExit('[FATAL] per-side overrides (--m1/--m2/--c1/--c2/--f1/--f2/--u1/--u2) given without '
		                 '--asymmetric.\n        Declare the asymmetry explicitly, or drop them.')
	if args.asymmetric and not _any_per_side(args):
		print('[WARNING] --asymmetric given but no per-side override: the pit is symmetric.')

	if args.profile:
		profiling(args)
	elif args.compare_age:
		play_age(args)
	elif args.reference or len(args.players) > 2:
		play_several_files(args)
	elif len(args.players) == 2:
		play(args)
	else:
		raise Exception('Please specify a player (ai folder, random, greedy or human)')


if __name__ == "__main__":
	main()
