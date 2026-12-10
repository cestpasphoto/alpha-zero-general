#!/usr/bin/env python3
"""Tune the evaluation (play) profile of a champion: numMCTSSims of the "Native" level, cpuct, fpu, universes.

Every pit is `pit.py --strict -Y`, the SAME checkpoint on both sides, only the tested knob differs. The search starts
from the default profile (m = training budget, cpuct 1.25, fpu 0.1, universes 1; fpu_root stays 0), then:

  1 universes  (chance games only, at the training budget): u2 vs u1, then u4 vs the best so far.
  2 budget     m vs m/2 with the retained universes, going down while m does not beat m/2 (never below --min-sims).
               Two levels or more down: a direct pit of the training budget against the retained one; if the
               training budget wins, the budget goes one level back up. With the budget lowered and u != 1, the
               retained u is checked again against u1 at that budget; if u1 is back, the best profile of each
               budget are compared directly (m<training> u<k> vs m<B> u1, budget rule) and the winner is kept.
  3 cpuct      0.8 vs 1.25 (if adopted: 0.5 vs 0.8). No higher value: 2.0 lost in 7 configurations out of 7 (Nov. 2026).
  4 fpu        0.0 vs 0.1 (no negative value), otherwise 0.3 vs 0.1 (if adopted: 0.5 vs 0.3).
  5 confirm    if cpuct, fpu or universes changed: final profile vs the default cpuct / fpu / universes at the
               retained budget, 2C games, independent of the pits that adopted the changes (their scores are biased
               upwards: a change is adopted after a good score). Kept if score >= 0.5, otherwise back to the default
               cpuct / fpu / universes (the budget stays).
  6 check      final profile vs default profile (budget included), C games, when step 5 did not already compare
               them: a sanity check against a gross mistake (WORSE if z <= -1.645), too short to measure the gain.

Decision rule of a candidate against the current value (games played in chunks, C = --chunk, default 100):
  after C games:  score < 0.5             -> rejected (futility stop)
  after 2C games: z < 1.0                 -> rejected (looser than the adoption threshold: a gain of +30 to +50 Elo
                                             goes on to 4C more often)
  after 4C games: z >= 1.645 -> adopted, otherwise rejected.
A tie keeps the current value, the one closer to the default. Budget pits work the other way: the smaller budget
(the candidate) is rejected if the bigger one wins (z >= 2.5 after C games, z >= 1.645 after 2C or 4C games),
otherwise adopted.
With --chunk 100: a null effect is adopted ~3.3% of the time, +30 Elo ~41%, +50 Elo ~78%, +80 Elo ~98% (binomial
model, no draws).

Deterministic games (opening uniqueness below 50%): the pit is replayed with --openings, which then stays on for
the rest of the run. The temperature is the one of pit --strict (0.5 -> 0, half-life 4 plies), not the web's.

Output: a summary table (one line per pit, from the candidate's point of view) and the gain against the default
profile, i.e. the sum of the Elo of the steps that changed the profile: optimistic, since a step is adopted only after a
good score (simulated bias +38 Elo for a true gain of 0, +17 at +30, ~0 above +80). In the -C folder: eval.json (every
pit, used by --resume), eval.tsv (one line per chunk); the final profile is written in the checkpoint itself under the
root key 'eval' (atomic rewrite, weights checked after).

The game is read from the checkpoint; giving it first (as in pit.py) is optional and only checked.

Example:
    ./tune_eval.py ../results/champions/azul2.pt -C ../results/eval_azul2
    ./tune_eval.py ../results/champions/azul2.pt -C ../results/eval_azul2 --resume
"""
import argparse
import datetime
import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import time

from scenario import TTY, color, num

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = 'tune_eval v1'
DETERMINISTIC = {'santorini', 'abalone'}   # no chance event inside the search tree: universes are not tuned
DEFAULT = dict(c=1.25, f=0.1, u=1)
FPU_ROOT = 0.0                             # not tuned, same as pit --strict and the web pages
Z = 1.645                                  # one-sided 5%
Z_CONTINUE = 1.0                           # candidate pits: z needed after 2C games to go on to 4C
Z_EARLY = 2.5                              # budget pits: the bigger budget wins after C games already (one-sided ~0.6%)
UNIQUENESS_MIN = 0.5
RE_RESULT = re.compile(r'^RESULT\s')
RE_WLD = re.compile(r'^\s*(\d+)-(\d+) \((\d+) draws\)')
RE_UNIQ = re.compile(r'opening uniqueness (\d+)%')
TAG = color('[eval]', '1;35')   # bold magenta


def say(msg):
	print(f'{TAG} {msg}', flush=True)


def warn(msg):
	say(color('WARNING', '1;33') + ' ' + msg)


def lab(text):
	return color(text, '1;36')


# ----------------------------------------------------------------------------- statistics

def stats(w, l, d):
	"""score, z, Elo, CI95 low, CI95 high: same formulas as pit.py (draws = 1/2)."""
	n = w + l + d
	if n == 0:
		return 0.5, 0.0, 0.0, float('nan'), float('nan')
	s = (w + 0.5 * d) / n
	var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * s ** 2) / n
	se = math.sqrt(var / n)
	if se > 0:
		z = (s - 0.5) / se
	else:   # all games won (or all lost, or all drawn)
		z = math.inf if s > 0.5 else (-math.inf if s < 0.5 else 0.0)

	def elo(x):
		x = min(max(x, 1e-6), 1 - 1e-6)
		return 400 * math.log10(x / (1 - x))
	return s, z, elo(s), elo(s - 1.96 * se), elo(s + 1.96 * se)


def fmt_stats(w, l, d):
	s, z, e, lo, hi = stats(w, l, d)
	return f'{w}-{l}-{d} n={w + l + d} score {s:.3f} · {e:+.0f} Elo [{lo:+.0f} ; {hi:+.0f}]'


def elo_se(w, l, d):
	"""(Elo, standard error of the Elo): the CI95 of stats() divided by 2 x 1.96 (nan when it is infinite)."""
	e, lo, hi = stats(w, l, d)[2:]
	se = (hi - lo) / (2 * 1.96)
	return e, (se if math.isfinite(se) and abs(lo) < 2000 and abs(hi) < 2000 else float('nan'))


# ----------------------------------------------------------------------------- profiles

def label(p):
	return f'm{p["m"]} c{num(p["c"])} f{num(p["f"])} u{p["u"]}'


def with_(p, **kw):
	q = dict(p)
	q.update(kw)
	return q


def knobs(a, b):
	"""The knobs of profile a that differ from profile b, e.g. 'm400' or 'u4'."""
	return ' '.join(x for x, y in zip(label(a).split(), label(b).split()) if x != y) or label(a)


FRESH_STEPS = ('5_confirm', '6_final_check')     # own games, never shared with an earlier pit of the same profiles
BUDGET_STEPS = ('2_budget', '2_budget_guard', '2_budget_recheck')   # played bigger (P1) vs smaller (P2): the candidate is P2


def view(rec, chunks=None):
	"""A pit from the candidate's point of view: candidate, current, w, l, d (of the candidate), adopted/rejected."""
	chunks = rec['chunks'] if chunks is None else chunks
	w, l, d = (sum(c[i] for c in chunks) for i in range(3))
	if rec['step'] in BUDGET_STEPS:
		dec = {'smaller': 'adopted', 'bigger': 'rejected'}.get(rec.get('decision'), rec.get('decision'))
		return knobs(rec['p2'], rec['p1']), knobs(rec['p1'], rec['p2']), l, w, d, dec
	return knobs(rec['p1'], rec['p2']), knobs(rec['p2'], rec['p1']), w, l, d, rec.get('decision')


# ----------------------------------------------------------------------------- run state

class Run:
	"""Run state, stored in <folder>/eval.json. Pits are memoised by their two profiles, so that --resume replays the
	decision procedure from the start and only plays the games still missing."""

	def __init__(self, args):
		self.args = args
		self.path = os.path.join(args.folder, 'eval.json')
		self.chain = []    # (Elo, standard error, knob) of each step that changed the profile, from the default one
		self.last = None
		self.check = None  # 'ok' / 'WORSE' / None (not run)
		self.check_key = None
		self.confirmed = None   # True / False / None (no cpuct / fpu / universes change to confirm)
		self.used = []     # keys of the pits on the decision path of this procedure (eval.json may hold older ones)
		self.state = {}
		if os.path.isfile(self.path):
			with open(self.path) as f:
				self.state = json.load(f)

	def save(self):
		os.makedirs(self.args.folder, exist_ok=True)
		with open(self.path + '.tmp', 'w') as f:
			json.dump(self.state, f, indent=1)
		os.replace(self.path + '.tmp', self.path)

	@property
	def cfg(self):
		return self.state['config']

	# --- one pit.py call
	def play_chunk(self, p1, p2, n_games):
		"""Plays n_games of p1 against p2, returns (wins of p1, wins of p2, draws, uniqueness or None, minutes)."""
		cfg = self.cfg
		cmd = [sys.executable, os.path.join(HERE, 'pit.py'), cfg['game'], cfg['checkpoint'], cfg['checkpoint'],
		       '-n', str(n_games), '--strict', '-Y']
		for key, opt in (('m', 'm'), ('c', 'c'), ('f', 'f'), ('u', 'u')):
			cmd += [f'--{opt}1', str(p1[key]), f'--{opt}2', str(p2[key])]
		if self.state['openings']:
			cmd += ['--openings']
		t0 = time.time()
		proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, text=True, bufsize=1,
		                        env=dict(os.environ, PYTHONUNBUFFERED='1'))   # stderr inherited: live progress
		wld, uniq, in_result = None, None, False
		for line in proc.stdout:
			print(line, end='', flush=True)
			m = RE_UNIQ.search(line)
			if m:
				uniq = int(m.group(1)) / 100
			if RE_RESULT.search(line):
				in_result = True
			elif in_result and RE_WLD.search(line):
				wld, in_result = tuple(int(x) for x in RE_WLD.search(line).groups()), False
		if proc.wait() != 0 or wld is None:
			raise SystemExit(f'[eval] pit.py failed (code {proc.returncode}), rerun with --resume')
		return wld + (uniq, (time.time() - t0) / 60)

	# --- a pit, played in chunks until its rule decides
	def pit(self, step, p1, p2, rule):
		"""rule(w, l, d) -> decision string, or None to play more games (the number given by next_n)."""
		key = f'{label(p1)} vs {label(p2)}' + (f' [{step}]' if step in FRESH_STEPS else '')
		rec = self.state['pits'].setdefault(key, dict(step=step, p1=p1, p2=p2, chunks=[]))
		rec['step'] = step   # the same comparison may come back under another step after a change of procedure
		if key not in self.used:
			self.used.append(key)
		while True:
			w, l, d = (sum(c[i] for c in rec['chunks']) for i in range(3))
			decision, target = rule(w, l, d)
			if decision is not None:
				break
			wc, lc, dc, uniq, minutes = self.play_chunk(p1, p2, target - (w + l + d))
			if uniq is not None and uniq < UNIQUENESS_MIN and not self.state['openings']:
				warn(f'opening uniqueness {uniq:.0%} < {UNIQUENESS_MIN:.0%}: replaying this pit with --openings '
				     '(kept for the rest of the run)')
				self.state['openings'] = True
				rec['chunks'] = []
				self.save()
				continue
			if uniq is not None and uniq < UNIQUENESS_MIN:
				warn(f'opening uniqueness {uniq:.0%} even with --openings: the effective n is smaller than shown')
			rec['chunks'].append([wc, lc, dc, uniq, minutes])
			self.save()
			self.write_tsv()
			self.estimate_t(p1, p2, wc + lc + dc, minutes)
		rec['decision'] = decision
		self.save()
		self.write_tsv()
		self.last = rec
		cand, cur, wv, lv, dv, dec = view(rec)
		minutes = sum(c[4] for c in rec['chunks'])
		say(f'{lab(step)} · {cand} vs {cur} · {fmt_stats(wv, lv, dv)} · {minutes:.0f} min → {lab(dec)}')
		return decision

	def chain_add(self, sign=1):
		"""The last pit changed the profile: its Elo (candidate's view, times sign) joins the gain vs default."""
		e, se = elo_se(*view(self.last)[2:5])
		knob = 'm' if self.last['step'] in BUDGET_STEPS else self.last['step'][2]   # u, c, f
		self.chain.append((sign * e, se, knob))

	def estimate_t(self, p1, p2, n, minutes):
		"""First chunk of the run: T = duration of 200 games m<max> vs m<max>, assuming time ∝ simulations."""
		if self.state.get('T_hours') is not None or n == 0:
			return
		m = self.cfg['max_sims']
		t = minutes / 60 * (200 / n) * (2 * m) / (p1['m'] + p2['m'])
		self.state['T_hours'] = t
		self.save()
		k_lo, k_typ, k_hi = (4.9, 6.7, 10) if self.cfg['tune_universes'] else (3.2, 5.2, 8)
		say(f'T ≈ {t:.1f} h (200 games m{m} vs m{m}) → expected total {k_lo * t:.0f} h if nothing changes, '
		    f'~{k_typ * t:.0f} h typical, up to ~{k_hi * t:.0f} h')

	# --- rules
	def candidate_rule(self, w, l, d):
		"""Candidate (P1) against the current value (P2): futility after C, z >= Z_CONTINUE after 2C, z >= Z after 4C."""
		c = self.cfg['chunk']
		n = w + l + d
		s, z = stats(w, l, d)[:2]
		if n < c:
			return None, c
		if n < 2 * c:
			return ('rejected', None) if s < 0.5 else (None, 2 * c)
		if n < 4 * c:
			return ('rejected', None) if z < Z_CONTINUE else (None, 4 * c)
		return ('adopted' if z >= Z else 'rejected'), None

	def budget_rule(self, w, l, d):
		"""Bigger budget (P1) against the smaller one (P2): the bigger one is kept only if it wins."""
		c = self.cfg['chunk']
		n = w + l + d
		z = stats(w, l, d)[1]
		if n < c:
			return None, c
		if n < 2 * c:
			return ('bigger', None) if z >= Z_EARLY else (None, 2 * c)
		if n < 4 * c:
			return ('bigger', None) if z >= Z else (None, 4 * c)
		return ('bigger' if z >= Z else 'smaller'), None

	def confirm_rule(self, w, l, d):
		"""Final profile (P1) against the default cpuct / fpu / universes (P2): 2C games, kept if score >= 0.5."""
		c = self.cfg['chunk']
		if w + l + d < 2 * c:
			return None, 2 * c
		return ('adopted' if stats(w, l, d)[0] >= 0.5 else 'rejected'), None

	def check_rule(self, w, l, d):
		"""Final profile (P1) against the default one (P2): C games, then 'ok', or 'WORSE' if clearly lost."""
		c = self.cfg['chunk']
		if w + l + d < c:
			return None, c
		return ('WORSE' if stats(w, l, d)[1] <= -Z else 'ok'), None

	def adopt(self, step, candidate, current):
		return self.pit(step, candidate, current, self.candidate_rule) == 'adopted'

	# --- report
	def write_tsv(self):
		"""One line per chunk (cumulative score of the pit), rebuilt from eval.json."""
		with open(os.path.join(self.args.folder, 'eval.tsv'), 'w') as f:
			f.write(f'# {TOOL} · {self.cfg["game"]} · {self.cfg["checkpoint"]}\n')
			f.write('\t'.join(['step', 'candidate', 'current', 'chunk', 'n_total', 'score', 'elo', 'uniqueness',
			                   'minutes', 'decision']) + '\n')
			for rec in self.state['pits'].values():
				for i, chunk in enumerate(rec['chunks']):
					cand, cur, w, l, d, dec = view(rec, rec['chunks'][:i + 1])
					wc, lc, dc = view(rec, [chunk])[2:5]
					s, z, e = stats(w, l, d)[:3]
					last = i == len(rec['chunks']) - 1
					f.write('\t'.join([rec['step'], cand, cur, f'{wc}-{lc}-{dc}', str(w + l + d), f'{s:.3f}', f'{e:+.0f}',
					                   '-' if chunk[3] is None else f'{chunk[3]:.0%}', f'{chunk[4]:.0f}',
					                   (dec or '') if last else '']) + '\n')
			total = sum(c[4] for rec in self.state['pits'].values() for c in rec['chunks'])
			f.write(f'# total pit time {total / 60:.1f} h\n')


# ----------------------------------------------------------------------------- procedure

def tune(run):
	cfg = run.cfg
	m_max = cfg['max_sims']
	p = dict(m=m_max, **DEFAULT)

	# 1. universes, at the training budget
	if cfg['tune_universes']:
		for u in (2, 4):
			if run.adopt('1_universes', with_(p, u=u), p):
				p = with_(p, u=u)
				run.chain_add()
	else:
		say('1_universes · skipped (deterministic game or --no-universes)')
	n_universes = len(run.chain)   # gain terms of step 1

	# 2. budget
	m = m_max
	while m // 2 >= cfg['min_sims']:
		if run.pit('2_budget', with_(p, m=m), with_(p, m=m // 2), run.budget_rule) == 'bigger':
			break
		m //= 2
		run.chain_add()
	if m <= m_max // 4:
		if run.pit('2_budget_guard', with_(p, m=m_max), with_(p, m=m), run.budget_rule) == 'bigger':
			m *= 2
			run.chain.pop()   # the last step down (2m -> m) is undone
			say(f'2_budget_guard · m{m_max} beats m{m // 2}: budget back up to m{m}')
	p = with_(p, m=m)
	if m < m_max and p['u'] != 1:
		if not run.adopt('2_universes_check', p, with_(p, u=1)):
			# the universes only helped at the training budget: best profile of each budget, compared directly
			hi, lo = with_(p, m=m_max), with_(p, u=1)
			if run.pit('2_budget_recheck', hi, lo, run.budget_rule) == 'bigger':
				p = hi
				run.chain = run.chain[:n_universes]
				say(f'2_budget_recheck · {label(hi)} beats {label(lo)}: back to the training budget')
			else:
				p = lo
				# path default -> hi (step 1) -> lo (this pit): budget terms, kept by the confirmation of step 5
				run.chain = [(e, se, 'm') for e, se, _ in run.chain[:n_universes]]
				run.chain_add()

	# 3. cpuct
	if run.adopt('3_cpuct', with_(p, c=0.8), p):
		p = with_(p, c=0.8)
		run.chain_add()
		if run.adopt('3_cpuct', with_(p, c=0.5), p):
			p = with_(p, c=0.5)
			run.chain_add()

	# 4. fpu (non-root only, never negative)
	if run.adopt('4_fpu', with_(p, f=0.0), p):
		p = with_(p, f=0.0)
		run.chain_add()
	elif run.adopt('4_fpu', with_(p, f=0.3), p):
		p = with_(p, f=0.3)
		run.chain_add()
		if run.adopt('4_fpu', with_(p, f=0.5), p):
			p = with_(p, f=0.5)
			run.chain_add()

	# 5. independent confirmation of the cpuct / fpu / universes changes, at the retained budget
	default = dict(m=m_max, **DEFAULT)
	base = with_(default, m=p['m'])
	if p != base:
		run.confirmed = run.pit('5_confirm', p, base, run.confirm_rule) == 'adopted'
		e, se = elo_se(*view(run.last)[2:5])
		# the confirmation replaces the (biased) adoption terms of cpuct / fpu / universes in the gain
		run.chain = [x for x in run.chain if x[2] == 'm'] + ([(e, se, 'confirm')] if run.confirmed else [])
		if not run.confirmed:
			say(f'5_confirm · score < 0.5: back to the default cpuct / fpu / universes at m{p["m"]}')
			p = base

	# 6. sanity check against the default profile, budget included (unless step 5 already compared them)
	if p != default and not (run.confirmed and base == default):
		run.check = run.pit('6_final_check', p, default, run.check_rule)
		run.check_key = f'{label(p)} vs {label(default)} [6_final_check]'
	return p


def gain_vs_default(chain):
	"""(text, dict) of the sum of the steps that changed the profile."""
	if not chain:
		return 'gain vs default: 0 (default profile kept)', dict(terms=[], elo=0.0, ci95=[0.0, 0.0])
	total = sum(x[0] for x in chain)
	se = math.sqrt(sum(x[1] ** 2 for x in chain))
	lo, hi = total - 1.96 * se, total + 1.96 * se
	ci = f'[{lo:+.0f} ; {hi:+.0f}]' if math.isfinite(se) else '[? ; ?]'
	text = f'gain vs default (optimistic) ≈ {" · ".join(f"{x[0]:+.0f}" for x in chain)} = {total:+.0f} Elo {ci}'
	return text, dict(terms=[round(x[0], 1) for x in chain], elo=round(total, 1),
	                  ci95=[round(lo, 1), round(hi, 1)] if math.isfinite(se) else None)


def print_summary(run, p, hours, gain_text):
	cfg = run.cfg
	say(f'summary · {TOOL} · {cfg["game"]} {cfg["num_players"]}p · '
	    f'{os.path.basename(os.path.dirname(cfg["checkpoint"]))}/{os.path.basename(cfg["checkpoint"])}')
	rows = []
	for rec in (run.state['pits'][k] for k in run.used):
		cand, cur, w, l, d, dec = view(rec)
		s, _, e = stats(w, l, d)[:3]
		rows.append([rec['step'], cand, cur, str(w + l + d), f'{s:.3f}', f'{e:+.0f}',
		             f'{sum(c[4] for c in rec["chunks"]):.0f}', dec or '-'])
	cols = ['step', 'candidate', 'vs current', 'n', 'score', 'Elo', 'min', 'decision']
	widths = [max(len(r[i]) for r in rows + [cols]) for i in range(len(cols))]
	right = {3, 4, 5, 6}
	for r in [cols] + rows:
		print('  '.join(x.rjust(w) if i in right else x.ljust(w) for i, (x, w) in enumerate(zip(r, widths))).rstrip())
	unused = len(run.state['pits']) - len(run.used)
	print(f'TOTAL TIME: {hours:.1f} h of pits' + (f' (incl. {unused} pit(s) off the final decision path, not shown)'
	                                               if unused else ''))
	print(gain_text)
	if run.confirmed is not None:
		rec = run.state['pits'][next(k for k in run.used if run.state['pits'][k]['step'] == '5_confirm')]
		cand, cur, w, l, d, _ = view(rec)
		s, _, e, lo, hi = stats(w, l, d)
		print(f'confirmation of {cand} vs {cur} (n={w + l + d}): score {s:.3f} · {e:+.0f} Elo [{lo:+.0f} ; {hi:+.0f}] → '
		      + ('kept' if run.confirmed else color('reverted to the default', '1;33')))
	if run.check:
		rec = run.state['pits'][run.check_key]
		s, _, e, lo, hi = stats(*view(rec)[2:5])
		text = (f'final check vs default (n={sum(view(rec)[2:5])}, rough): score {s:.3f} · {e:+.0f} Elo '
		        f'[{lo:+.0f} ; {hi:+.0f}] → {run.check}')
		print(color(text, '1;31') + '  <-- the final profile loses against the default: check the steps'
		      if run.check == 'WORSE' else text)
	default = dict(m=cfg['max_sims'], **DEFAULT)
	hl = (lambda x: color(x, '1;33')) if TTY else (lambda x: f'{x}*')   # bold yellow, or * when piped (tee)
	text = ' '.join(hl(x) if x != y else x for x, y in zip(label(p).split(), label(default).split()))
	print(f'final profile: {text}' + (' (= default)' if p == default else
	                                  ('' if TTY else '   (* = changed from the default)')), flush=True)


# ----------------------------------------------------------------------------- checkpoint

def sha256(path):
	h = hashlib.sha256()
	with open(path, 'rb') as f:
		for block in iter(lambda: f.read(1 << 20), b''):
			h.update(block)
	return h.hexdigest()


def same(a, b):
	import torch
	if torch.is_tensor(a) or torch.is_tensor(b):
		return torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
	if isinstance(a, dict) and isinstance(b, dict):
		return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
	if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
		return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
	return a == b


def write_eval(path, ev):
	"""Adds (or replaces) the root key 'eval' of a .pt: atomic rewrite, everything else checked identical first."""
	import torch
	ckpt = torch.load(path, map_location='cpu', weights_only=True)
	ckpt['eval'] = ev
	tmp = path + '.eval_tmp'
	torch.save(ckpt, tmp)
	back = torch.load(tmp, map_location='cpu', weights_only=True)
	if not same(back, ckpt):
		os.remove(tmp)
		raise SystemExit(f'[eval] re-read of {tmp} differs from the original: {path} left unchanged')
	os.replace(tmp, path)


def read_checkpoint(path):
	import torch
	ckpt = torch.load(path, map_location='cpu', weights_only=True)
	return ckpt.get('game'), ckpt.get('num_players'), ckpt.get('args', {}) or {}, ckpt.get('eval')


def code_players(game):
	"""NUMBER_PLAYERS of the current game code (module attribute read by GameSwitcher.import_game)."""
	sys.path.insert(0, HERE)
	from GameSwitcher import class_names_dict
	if game not in class_names_dict:
		raise SystemExit(f'[eval] unknown game "{game}" ({", ".join(class_names_dict)})')
	cls = class_names_dict[game]
	return getattr(importlib.import_module(f'{game}.{cls}Game'), 'NUMBER_PLAYERS')


# ----------------------------------------------------------------------------- main

def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument('first', metavar='[game] checkpoint',
	                    help='champion .pt (its key "eval" is written at the end), optionally preceded by the game name')
	parser.add_argument('checkpoint', nargs='?', default=None, help=argparse.SUPPRESS)
	parser.add_argument('--folder', '-C', required=True, help='run folder: eval.json, eval.tsv')
	parser.add_argument('--max-sims', type=int, default=None,
	                    help='top budget (default and maximum: training numMCTSSims); with --resume, replaces the stored one')
	parser.add_argument('--min-sims', type=int, default=None,
	                    help='lowest budget tested (default 200); with --resume, replaces the stored one')
	parser.add_argument('--openings', action='store_true', help='every pit with --openings from the start')
	parser.add_argument('--no-universes', action='store_true', help='skip the universes step')
	parser.add_argument('--chunk', type=int, default=100, help='games per chunk C (looks after C, 2C, 4C games)')
	parser.add_argument('--no-write', action='store_true', help='do not write the profile into the checkpoint')
	parser.add_argument('--resume', action='store_true', help='continue the run stored in <folder>/eval.json')
	args = parser.parse_args()
	args.game, args.checkpoint = (args.first, args.checkpoint) if args.checkpoint else (None, args.first)

	args.checkpoint = os.path.abspath(args.checkpoint)
	args.folder = os.path.abspath(args.folder)
	if not os.path.isfile(args.checkpoint):
		raise SystemExit(f'[eval] no file {args.checkpoint}')
	if args.chunk <= 0 or args.chunk % 4:
		raise SystemExit('[eval] --chunk must be a positive multiple of 4 (pit.py --openings plays games by 4)')
	run = Run(args)
	if run.state and not args.resume:
		raise SystemExit(f'[eval] {run.path} exists: use --resume or another -C')

	game_ckpt, players_ckpt, train_args, old_eval = read_checkpoint(args.checkpoint)
	if args.game is None:
		if not game_ckpt:
			raise SystemExit('[eval] the checkpoint has no game name (old format?): give it first, e.g. '
			                 'tune_eval.py azul a.pt -C ...')
		args.game = game_ckpt
	elif game_ckpt and game_ckpt != args.game:
		raise SystemExit(f'[eval] the checkpoint was saved by game "{game_ckpt}", not "{args.game}"')
	players_code = code_players(args.game)
	if players_ckpt is not None and int(players_ckpt) != int(players_code):
		raise SystemExit(f'[eval] the checkpoint has num_players={players_ckpt} but the code has NUMBER_PLAYERS='
		                 f'{players_code}: set it in the game code first (one numba cache per player count)')
	m_train = train_args.get('numMCTSSims')

	if run.state:
		cfg = run.cfg
		if cfg['checkpoint'] != args.checkpoint:
			raise SystemExit(f'[eval] {run.path} belongs to {cfg["checkpoint"]}')
		if args.openings and not run.state['openings']:
			run.state['openings'] = True
			say('--openings switched on for the pits still to play')
		for key, value in (('min_sims', args.min_sims), ('max_sims', args.max_sims)):
			if value is not None and value != cfg[key]:
				if key == 'max_sims' and m_train is not None and value > int(m_train):
					raise SystemExit(f'[eval] --max-sims {value} above the training budget {m_train}')
				say(f'{key} {cfg[key]} -> {value} (decisions recomputed, the games already played are kept)')
				cfg[key] = value
		run.save()
		say(f'resuming {run.path}: {sum(len(r["chunks"]) for r in run.state["pits"].values())} chunk(s) already played '
		    '(stored settings kept, except --min-sims / --max-sims / --openings when given)')
	else:
		if m_train is None and args.max_sims is None:
			raise SystemExit('[eval] numMCTSSims missing from the checkpoint args: give --max-sims')
		m_max = args.max_sims if args.max_sims is not None else int(m_train)
		if m_train is not None and m_max > int(m_train):
			warn(f'--max-sims {m_max} above the training budget {m_train}: using {m_train}')
			m_max = int(m_train)
		run.state = dict(tool=TOOL, openings=args.openings, pits={}, T_hours=None, config=dict(
			game=args.game, checkpoint=args.checkpoint, sha256=sha256(args.checkpoint), num_players=int(players_code),
			max_sims=m_max, min_sims=args.min_sims if args.min_sims is not None else 200, chunk=args.chunk,
			tune_universes=(args.game not in DETERMINISTIC and not args.no_universes),
			started=datetime.datetime.now().astimezone().isoformat(timespec='seconds')))
		run.save()
		say(f'{TOOL} · {args.game} {players_code}p · {args.checkpoint} · start m{m_max} c1.25 f0.1 u1 · '
		    f'universes {"tuned" if run.cfg["tune_universes"] else "not tuned"} · chunks of {args.chunk}'
		    + (' · --openings' if args.openings else ''))
	if old_eval:
		warn(f'the checkpoint already has an eval profile ({old_eval.get("tuned_at", "-")}): it will be replaced')

	t0 = time.time()
	p = tune(run)
	run.write_tsv()

	n_pits = len(run.state['pits'])
	hours = sum(c[4] for rec in run.state['pits'].values() for c in rec['chunks']) / 60
	pits = []
	for rec in (run.state['pits'][k] for k in run.used):
		cand, cur, w, l, d, dec = view(rec)
		s, _, e = stats(w, l, d)[:3]
		pits.append(dict(step=rec['step'], candidate=cand, current=cur, w=w, l=l, d=d, score=round(s, 4),
		                 elo=round(e, 1), decision=dec))
	gain_text, gain = gain_vs_default(run.chain)
	ev = dict(numMCTSSims=p['m'], cpuct=p['c'], fpu=p['f'], fpu_root=FPU_ROOT, universes=p['u'], tool=TOOL,
	          tuned_at=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
	          openings=run.state['openings'], pit_hours=round(hours, 2), gain_vs_default=gain,
	          confirmed=run.confirmed, final_check=run.check, pits=pits)
	run.state['final'] = ev
	run.save()

	print_summary(run, p, hours, gain_text)
	say(f'{n_pits} pits · {hours:.1f} h of pits ({(time.time() - t0) / 3600:.1f} h this session)')
	if args.no_write:
		say('--no-write: checkpoint left unchanged')
	elif sha256(args.checkpoint) != run.cfg['sha256']:
		warn(f'{args.checkpoint} changed since the start of the run: profile NOT written (it is in {run.path})')
	else:
		write_eval(args.checkpoint, ev)
		run.cfg['sha256'] = sha256(args.checkpoint)
		run.save()
		say(f'written into {args.checkpoint} (key "eval")')


if __name__ == '__main__':
	main()
