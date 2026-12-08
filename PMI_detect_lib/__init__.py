from .pmi_OBB_detect import *
from .pmi_zero_detect import *
from .vlm_pmi import *
from .pic_dsu import *
from .blank_estimation import *
from .blank_estimation_html import *
from .speculative_decoding import (
    SpeculativeDecoder,
    available_speculative_backends,
    register_speculative_backend,
)

# Speculative decoding backends: besides Medusa, register the JetSpec / EAGLE3 /
# DSpark draft heads. All three runtimes share medusa_runtime's hybrid-Cache
# rollback and verification loop with identical statistics. Registration is
# idempotent; switching backends only requires pointing
# VLM_SPECULATIVE_METHOD / SPECULATIVE_METHOD at "jetspec" / "eagle3" /
# "dspark" together with the matching *_final.pt checkpoint.
from .jetspec_runtime import JetSpecSpeculativeDecoder
from .eagle3_runtime import Eagle3SpeculativeDecoder
from .dspark_runtime import DSparkSpeculativeDecoder


def _register_pmi_speculative_backends():
    for backend_name, backend_cls in (
        ("jetspec", JetSpecSpeculativeDecoder),
        ("eagle3", Eagle3SpeculativeDecoder),
        ("dspark", DSparkSpeculativeDecoder),
    ):
        register_speculative_backend(
            backend_name,
            lambda model, checkpoint, options, cls=backend_cls: cls(
                model, checkpoint, options
            ),
        )


_register_pmi_speculative_backends()
