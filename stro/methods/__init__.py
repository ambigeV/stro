from stro.methods.base import MTOMethodBase
from stro.methods.parego_posthoc import ParEGOPosthoc
from stro.methods.full_mtgp import FullMTGP, make_full_mtgp_surrogates
from stro.methods.parego_amt import ParEGOAMT

# Name -> MTO method class (for run_minimal and experiment scripts)
METHOD: dict[str, type] = {
    "parego": ParEGOPosthoc,
    "parego_posthoc": ParEGOPosthoc,
    "full_mtgp": FullMTGP,
    "parego_amt": ParEGOAMT,
}

__all__ = ["MTOMethodBase", "ParEGOPosthoc", "FullMTGP", "ParEGOAMT", "make_full_mtgp_surrogates", "METHOD"]
