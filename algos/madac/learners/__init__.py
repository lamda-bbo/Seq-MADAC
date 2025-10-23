from .q_learner import QLearner
from .coma_learner import COMALearner
from .qtran_learner import QLearner as QTranLearner
from .actor_critic_learner import ActorCriticLearner
from .maddpg_learner import MADDPGLearner
from .ppo_learner import PPOLearner
from .sadn_learner import SADNLearner
from .ppo_learner_ar import PPOLearnerAr
REGISTRY = {}

REGISTRY["q_learner"] = QLearner
REGISTRY["coma_learner"] = COMALearner
REGISTRY["qtran_learner"] = QTranLearner
REGISTRY["actor_critic_learner"] = ActorCriticLearner
REGISTRY["maddpg_learner"] = MADDPGLearner
REGISTRY["ppo_learner"] = PPOLearner
REGISTRY["sadn_learner"] = SADNLearner
REGISTRY['happo_learner'] = HAPPOLearner
REGISTRY['happo_reverse_learner'] = HAPPOReverseLearner
REGISTRY['happo_rand_learner'] = HAPPORandLearner
REGISTRY["ppo_learner_ar"] = PPOLearnerAr

