REGISTRY = {}

from .basic_controller import BasicMAC
from .non_shared_controller import NonSharedMAC
from .maddpg_controller import MADDPGMAC
from .seq_controller import SeqMAC
from .seq_reverse_controller import SeqReverseMAC

REGISTRY["basic_mac"] = BasicMAC
REGISTRY["non_shared_mac"] = NonSharedMAC
REGISTRY["maddpg_mac"] = MADDPGMAC
REGISTRY["seq_mac"] = SeqMAC
REGISTRY["seqreverse_mac"] = SeqReverseMAC