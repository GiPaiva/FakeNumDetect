"""FakeNumDetect: deteccao de dados numericos possivelmente fabricados.

Uso basico (ver README):

    from fakenumdetect import FakeNumDetect
    det = FakeNumDetect().fit(dados_de_referencia)
    res = det.detect(dados_novos)
    det.report(res, "relatorio.html")

A classe e importada sob demanda: quem usa so os modulos estatisticos
(ex.: fakenumdetect.estatisticas.ModuleBenford) nao carrega o PyTorch.
"""

__all__ = ["FakeNumDetect", "ResultadoDeteccao"]


def __getattr__(nome):
    if nome in __all__:
        from fakenumdetect.api import ModuleFakeNumDetect
        return getattr(ModuleFakeNumDetect, nome)
    raise AttributeError(f"module 'fakenumdetect' has no attribute '{nome}'")
