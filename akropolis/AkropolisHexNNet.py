import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .AkropolisConstants import N_COLORS, CITY_SIZE, CITY_AREA, CONSTR_SITE_SIZE, CODES_LIST, N_ORIENTS, N_STACKS

# =============================================================================
# Hex-exact architecture for Akropolis (V35), selected with -V like the others (see NNet.py).
#
# Cities are stored in odd-r OFFSET coordinates: the 6 neighbours of (r, q) depend on the parity of r. A plain
# 3x3 Conv2d (translation invariant, no position input) sees 8 cells, 2 of which are not neighbours, and which
# ones depends on the row parity it cannot see. In AXIAL coordinates (r, qa = q - (r - (r & 1)) / 2) the
# neighbourhood is a FIXED stencil: a 3x3 kernel without its (-1,-1) and (+1,+1) corners. So each city is
# sheared once into a CITY_SIZE x AX_W axial image (cells outside the offset rectangle get an 'off board' code),
# every convolution is an exact hex convolution, and the policy reads the 3 cells a tile really covers: hexes
# (h0, h1, h2) of orientation o land on (cell + DIR_AX[o], cell, cell + DIR_AX[o+1]) whatever the row parity.
# The 3-hex combination is one fixed grouped conv. Only two Gathers: the shear of the input planes, and the
# final unshear of the logits with the 6 orientations as contiguous inner block (onnxruntime's Gather is slow
# when it copies scalars one by one: a per-scalar policy gather was 40 % of the latency in a first draft).
# The tables are checked at import against the game's own NEIGHBORS and PATTERNS. Inputs: tile description
# (embedding), height, and 'same height / same tile as neighbour' bits (the raw tile ID itself is never fed),
# normalised scores, slot index of each construction-site tile (= its price in stones).
# The padding column of the shear is appended with torch.cat, not F.pad: the legacy exporter turns F.pad into a
# Pad whose pads vector is built with a step -1 Slice, which it cannot fold (harmless 'Constant folding' warning).
#
# V35  hex trunk on the own city (opponent cities are not read), pattern policy head, value from the scores,
#      game context and construction site (no city input). Selected in Dec. 2026 against V31 and three
#      variants (city-aware value, global pooling, champion-style policy head): all hex variants beat V31 by
#      +100 to +300 Elo in the same light recipe, and could not be ranked among themselves (run-to-run variance
#      ~185 Elo); V35 is the simplest and cheapest of them. See claude/archi_akropolis3p_2026-12.md.
# =============================================================================

OFF_BOARD = len(CODES_LIST)          # extra embedding row for the axial padding cells
AX_SHIFT = (CITY_SIZE - 1) // 2      # qa = q - floor(r/2) lies in [-AX_SHIFT, CITY_SIZE-1]
AX_W = CITY_SIZE + AX_SHIFT
AX_AREA = CITY_SIZE * AX_W
# axial (dr, dqa) of the 6 directions, in the order of DIRECTIONS_EVEN/ODD (SW, SE, E, NE, NW, W)
DIR_AX = [(1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1)]
SAME_DIRS = (0, 1, 2)               # SW, SE, E: one direction per adjacency
HEX_MASK = np.array([[0, 1, 1], [1, 1, 1], [1, 1, 0]], dtype=np.float32)


def _tables():
	from .AkropolisLogicNumba import NEIGHBORS, PATTERNS
	off_to_ax = np.zeros(CITY_AREA, dtype=np.int64)                 # offset idx -> axial flat idx
	ax_to_off = np.full(AX_AREA, CITY_AREA, dtype=np.int64)         # axial flat idx -> offset idx (CITY_AREA = pad)
	for idx in range(CITY_AREA):
		r, q = divmod(idx, CITY_SIZE)
		qa = q - (r - (r & 1)) // 2 + AX_SHIFT
		assert 0 <= qa < AX_W
		off_to_ax[idx] = r * AX_W + qa
		ax_to_off[r * AX_W + qa] = idx
	def ax(idx):
		r, q = divmod(int(idx), CITY_SIZE)
		return r, q - (r - (r & 1)) // 2
	for idx in range(CITY_AREA):          # every game neighbour is one of the 6 stencil offsets
		r, qa = ax(idx)
		for n in NEIGHBORS[idx]:
			if n >= 0:
				assert (ax(n)[0] - r, ax(n)[1] - qa) in DIR_AX, 'axial neighbour table mismatch'
	for p in range(CITY_AREA * N_ORIENTS):   # tile hexes = (cell + DIR_AX[o], cell, cell + DIR_AX[o+1])
		if PATTERNS[p, 0] < 0:
			continue
		o = p % N_ORIENTS
		rc, qc = ax(PATTERNS[p, 1])
		for j, d in ((0, DIR_AX[o]), (2, DIR_AX[(o + 1) % N_ORIENTS])):
			rj, qj = ax(PATTERNS[p, j])
			assert (rj - rc, qj - qc) == d, 'axial pattern table mismatch'
	return off_to_ax, ax_to_off

OFF_TO_AX, AX_TO_OFF = _tables()


class HexConv(nn.Conv2d):
	"""3x3 convolution restricted to the 7-cell hex stencil of the axial layout. The mask multiplies two
	initializers, so the ONNX exporter folds it: no runtime cost."""
	def __init__(self, cin, cout, groups=1, bias=True):
		super().__init__(cin, cout, kernel_size=3, padding=1, groups=groups, bias=bias)
		self.register_buffer('hex_mask', torch.from_numpy(HEX_MASK).view(1, 1, 3, 3), persistent=False)

	def forward(self, x):
		return F.conv2d(x, self.weight * self.hex_mask, self.bias, padding=1, groups=self.groups)


class HexBlock(nn.Module):
	"""Depthwise hex conv + pointwise conv + BN + hardswish, residual (cheapest exact hex mixing)."""
	def __init__(self, c):
		super().__init__()
		self.dw = HexConv(c, c, groups=c, bias=False)
		self.pw = nn.Conv2d(c, c, kernel_size=1, bias=False)
		self.bn = nn.BatchNorm2d(c)

	def forward(self, x):
		return x + F.hardswish(self.bn(self.pw(self.dw(x))))


class AkropolisHexNNet(nn.Module):
	additive_param_prefixes = ()

	VERSIONS = {
		#     D: embedding, C: trunk channels, L: hex blocks on the own city, K: rank of the per-hex policy,
		#     X: context width
		35: dict(D=8, C=16, L=3, K=12, X=32),
	}

	def __init__(self, game, args):
		super().__init__()
		self.args = args
		self.version = args['nn_version']
		self.num_players = P = game.num_players
		self.action_size = game.getActionSize()
		assert self.action_size == CONSTR_SITE_SIZE * CITY_AREA * N_ORIENTS
		cfg = self.VERSIONS[self.version]
		D, C, K, X = cfg['D'], cfg['C'], cfg['K'], cfg['X']
		self.C, self.K = C, K

		# ---- constant tables
		self.register_buffer('ax_to_off', torch.from_numpy(AX_TO_OFF), persistent=False)
		self.register_buffer('off_to_ax', torch.from_numpy(OFF_TO_AX), persistent=False)
		offboard = (AX_TO_OFF == CITY_AREA).astype(np.float32)
		self.register_buffer('offboard_code', torch.from_numpy(offboard * OFF_BOARD).view(1, AX_AREA), persistent=False)
		# fixed difference stencils on (height, tileID): value(cell) - value(neighbour d) for the 3 directions SW, SE, E
		# (each adjacency of the grid is seen once; the hex convs propagate it to the other side)
		diff = np.zeros((6, 2, 3, 3), dtype=np.float32)
		for c in range(2):
			for i, d in enumerate(SAME_DIRS):
				dr, dq = DIR_AX[d]
				diff[c * 3 + i, c, 1, 1] = 1.
				diff[c * 3 + i, c, 1 + dr, 1 + dq] = -1.
		self.register_buffer('diff_w', torch.from_numpy(diff), persistent=False)
		# scalar normalisation (the state stores raw int8): plazas, districts, score code (s//2 - 128), stones, round, stacks
		pl_scale = np.zeros((3 * P, N_COLORS), dtype=np.float32)
		pl_shift = np.zeros((3 * P, N_COLORS), dtype=np.float32)
		pl_scale[:P, :] = 1 / 4.                 # plazas
		pl_scale[P:2 * P, :] = 1 / 16.           # districts weighted by height
		pl_scale[2 * P:, 0] = 2 / 100.           # total score = (code + 128) * 2
		pl_shift[2 * P:, 0] = 128 * 2 / 100.
		pl_scale[2 * P:, 1] = 1 / 8.             # stones
		self.register_buffer('pl_scale', torch.from_numpy(pl_scale).flatten(), persistent=False)
		self.register_buffer('pl_shift', torch.from_numpy(pl_shift).flatten(), persistent=False)
		self.register_buffer('glob_scale', torch.tensor([1 / (3 * N_STACKS * P), 1 / N_STACKS]), persistent=False)

		# ---- own-city trunk
		self.embed = nn.Embedding(len(CODES_LIST) + 1, D)
		self.stem = nn.Conv2d(D + 1 + 6, C, kernel_size=1, bias=False)    # embedding, height, 6 'same as neighbour' bits
		self.stem_bn = nn.BatchNorm2d(C)
		self.own = nn.ModuleList([HexBlock(C) for _ in range(cfg['L'])])

		# ---- context: scalars, then one vector per construction-site slot
		self.ctx = nn.Sequential(nn.Linear(3 * P * N_COLORS + 2, X), nn.BatchNorm1d(X), nn.Hardswish())
		self.tile_embed = nn.Embedding(len(CODES_LIST), D)
		self.slot_embed = nn.Parameter(torch.zeros(CONSTR_SITE_SIZE, X))   # slot index = price in stones
		self.tile_mlp = nn.Sequential(nn.Linear(3 * D + X, X), nn.Hardswish())

		# ---- policy: per slot, 3 hex vectors (dot product with the cell features) + 1 bias
		self.pol_proj = nn.Conv2d(C, K, kernel_size=1)
		self.tile_head = nn.Linear(X, 3 * K + 1)
		# fixed grouped conv (one group per slot): input (hex 0, hex 1, hex 2) score maps, output orientation o
		# = hex0(cell + DIR_AX[o]) + hex1(cell) + hex2(cell + DIR_AX[o+1])
		comb = np.zeros((N_ORIENTS, 3, 3, 3), dtype=np.float32)
		for o in range(N_ORIENTS):
			(r0, q0), (r2, q2) = DIR_AX[o], DIR_AX[(o + 1) % N_ORIENTS]
			comb[o, 0, 1 + r0, 1 + q0] = 1.
			comb[o, 1, 1, 1] = 1.
			comb[o, 2, 1 + r2, 1 + q2] = 1.
		self.register_buffer('comb_w', torch.from_numpy(np.tile(comb, (CONSTR_SITE_SIZE, 1, 1, 1))), persistent=False)

		# ---- value
		self.value = nn.Sequential(nn.Linear(X + CONSTR_SITE_SIZE * X, X), nn.Hardswish(), nn.Linear(X, P))

		self.register_buffer('lowvalue', torch.FloatTensor([-1e8]), persistent=False)

	# -------------------------------------------------------------------------
	def _own_city(self, x):
		"""(N, H, W, 3P+2) -> (N, C, H, AX_W) axial features of the current player's city after the stem."""
		N, P = x.shape[0], self.num_players
		raw = x[:, :, :, 0:3 * P:P].reshape(N, CITY_AREA, 3).transpose(1, 2)   # (N, descr/height/tileID, CITY_AREA)
		raw = torch.cat([raw, raw[:, :, :1] * 0.], dim=2)                     # padding column (no Pad op: see below)
		raw = raw.index_select(2, self.ax_to_off)                             # (N, 3, AX_AREA), padding cells = 0
		descr = (raw[:, 0] + self.offboard_code).clamp(0, OFF_BOARD).long()
		emb = self.embed(descr).permute(0, 2, 1).reshape(N, -1, CITY_SIZE, AX_W)
		ht = raw[:, 1:3].reshape(N, 2, CITY_SIZE, AX_W)
		# same height / same tile as neighbour d. The differences are integers, but a 3x3 conv backend may compute
		# them inexactly (e.g. Winograd), so test |d| < 0.5 rather than d == 0: same bits on every backend.
		same = (F.conv2d(ht, self.diff_w, padding=1).abs() < 0.5).float()
		return F.hardswish(self.stem_bn(self.stem(torch.cat([emb, ht[:, :1] * 0.25, same], dim=1))))

	def forward(self, input_data, valid_actions):
		N, CS, K, P = input_data.shape[0], CONSTR_SITE_SIZE, self.K, self.num_players
		per_pl = input_data[:, :3 * P, :N_COLORS, 3 * P].reshape(N, -1)
		glob = input_data[:, CS + 1, :2, 3 * P + 1]
		constr = input_data[:, :CS, :3, 3 * P + 1].clamp(0, len(CODES_LIST) - 1).long()

		# context and one vector per slot
		ctx = self.ctx(torch.cat([per_pl * self.pl_scale + self.pl_shift, glob * self.glob_scale], dim=1))   # (N, X)
		tiles = self.tile_embed(constr).reshape(N, CS, -1)                                                  # (N, CS, 3D)
		t = self.tile_mlp(torch.cat([tiles, ctx.unsqueeze(1).expand(-1, CS, -1)], dim=2)) + self.slot_embed  # (N, CS, X)

		# own city
		own = self._own_city(input_data)                                            # (N, C, H, AX_W)
		for block in self.own:
			own = block(own)

		# policy
		zp = self.pol_proj(own).reshape(N, K, AX_AREA)
		th = self.tile_head(t)
		g = th[:, :, :3 * K].reshape(N, CS * 3, K)
		maps = torch.matmul(g, zp).reshape(N, CS * 3, CITY_SIZE, AX_W)             # score of tile hex j on each cell
		logits = F.conv2d(maps, self.comb_w, padding=1, groups=CS)                  # (N, CS*6, H, AX_W)
		logits = logits.reshape(N, CS, N_ORIENTS, AX_AREA).transpose(2, 3).index_select(2, self.off_to_ax)
		logits = logits + th[:, :, 3 * K:].unsqueeze(-1)                           # (N, CS, CELLS, 6) = action layout
		pi = torch.where(valid_actions, logits.reshape(N, -1), self.lowvalue)

		# value
		v = self.value(torch.cat([ctx, t.reshape(N, -1)], dim=1))

		return F.log_softmax(pi, dim=1), torch.tanh(v)
