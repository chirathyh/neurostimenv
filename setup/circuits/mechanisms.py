"""Load the single NMODL build shared by the human cortical circuits."""

from pathlib import Path

from decouple import config
import neuron


CORTICAL_MOD_DIR = Path(__file__).resolve().parent / "L23Net" / "mod"


def load_cortical_mechanisms() -> Path:
    path = Path(config("L23NET_MECHANISM_PATH", default=str(CORTICAL_MOD_DIR))).resolve()
    if str(path) not in neuron.nrn_dll_loaded and not neuron.load_mechanisms(str(path)):
        raise RuntimeError(
            f"Cortical mechanisms were not found under {str(path)!r}. "
            "Compile setup/circuits/L23Net/mod with nrnivmodl and set "
            "L23NET_MECHANISM_PATH to the build directory."
        )
    return path
