"""
ModuleExcecoes.py

Erros com nome proprio da FakeNumDetect, previstos no TCC1. Cada um
indica um tipo de problema COM O DADO, para que um programa que usa a
biblioteca possa reagir a cada caso (por exemplo, pular uma tabela com
poucos dados e seguir para a proxima).

Todos herdam de FakeNumDetectError, que herda de ValueError: codigo que ja
tratava ValueError continua funcionando. Erros de parametro (por exemplo,
correcao="xyz") e de formato de arquivo nos carregadores continuam sendo
ValueError comum, porque nao sao problemas do dado analisado.
"""


class FakeNumDetectError(ValueError):
    """Base de todos os erros de dado da FakeNumDetect."""


class EmptyDataError(FakeNumDetectError):
    """O dado esta vazio ou nao tem nenhum valor valido para a tecnica
    (ex.: nenhum digito significativo para o Benford)."""


class InsufficientDataError(FakeNumDetectError):
    """Ha dado, mas pouco demais para a tecnica (ex.: referencia com menos
    registros que o minimo, SPRITE com N = 1)."""


class InvalidDataTypeError(FakeNumDetectError):
    """O dado nao tem o tipo ou o formato que a tecnica exige (ex.: colunas
    de texto, valores ausentes, colunas diferentes das do fit)."""


class BenfordInapplicableError(FakeNumDetectError):
    """A coluna nao atende aos pressupostos da Lei de Benford (poucos
    valores, ou valores que nao cobrem varias ordens de grandeza)."""


class NoApplicableTechniqueError(FakeNumDetectError):
    """Nenhuma tecnica pode ser aplicada ao dado (ex.: nenhum score
    disponivel para combinar no score unificado)."""
