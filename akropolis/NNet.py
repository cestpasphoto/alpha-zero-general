import sys
sys.path.append('../../')
from GenericNNetWrapper import GenericNNetWrapper
from .AkropolisNNet import AkropolisNNet as nn_model
from .AkropolisHexNNet import AkropolisHexNNet

class NNetWrapper(GenericNNetWrapper):
	def init_nnet(self, game, nn_args):
		model = AkropolisHexNNet if nn_args['nn_version'] in AkropolisHexNNet.VERSIONS else nn_model
		self.nnet = model(game, nn_args)
