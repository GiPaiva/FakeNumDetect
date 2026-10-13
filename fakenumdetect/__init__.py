"""FakeNumDetect: deteccao de dados numericos possivelmente fabricados.

Uso basico (ver README):

    from fakenumdetect import FakeNumDetect
    det = FakeNumDetect().fit(dados_de_referencia)
    res = det.detect(dados_novos)
    det.report(res, "relatorio.html")

A classe e importada sob demanda: quem usa so os modulos estatisticos
(ex.: fakenumdetect.estatisticas.ModuleBenford) nao carrega o PyTorch.
Os erros com nome proprio (ModuleExcecoes) tambem podem ser importados daqui.
"""

from fakenumdetect.ModuleExcecoes import (  # leves: nao carregam o PyTorch
    BenfordInapplicableError,
    EmptyDataError,
    FakeNumDetectError,
    InsufficientDataError,
    InvalidDataTypeError,
    NoApplicableTechniqueError,
)

_CLASSES_API = ["FakeNumDetect", "ResultadoDeteccao"]
__all__ = _CLASSES_API + ["FakeNumDetectError", "EmptyDataError", "InsufficientDataError",
                          "InvalidDataTypeError", "BenfordInapplicableError", "NoApplicableTechniqueError"]


def __getattr__(nome):
    if nome in _CLASSES_API:
        from fakenumdetect.api import ModuleFakeNumDetect
        return getattr(ModuleFakeNumDetect, nome)
    raise AttributeError(f"module 'fakenumdetect' has no attribute '{nome}'")
