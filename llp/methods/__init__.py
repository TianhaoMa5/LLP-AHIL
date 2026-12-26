from .ahil import AHIL
from .dllp import DLLP
from .llp_vat import LLPVAT
from .rot import ROT
from .softmatch import SoftMatch
from .supervised import Supervised

METHODS = {
    "ahil": AHIL,
    "dllp": DLLP,
    "vat": LLPVAT,
    "rot": ROT,
    "softmatch": SoftMatch,
    "supervised": Supervised,
}
