import importlib.util
import os
import sys

EXPERIMENTS = [
    "./experiments/run_autoencoder_breastw.py",
    "./experiments/run_autoencoder_fakedata.py",
    "./experiments/run_autoencoder_jarfraud.py",
    "./experiments/run_autoencoder_macrodata.py",
    "./experiments/run_isolation_forest_breastw.py",
    "./experiments/run_isolation_forest_fakedata.py",
    "./experiments/run_isolation_forest_jarfraud.py",
    "./experiments/run_isolation_forest_macrodata.py",
    # "./experiments/run_comparacao_estatistica.py",
    "./experiments/run_kfold_breastw_etapa1.py",
    "./experiments/run_kfold_comparacao.py"
]

def run_script(script_path):
    """Carrega e executa a função main() de um script sem modificar o arquivo original."""
    script_name = os.path.splitext(os.path.basename(script_path))[0]
    # os scripts importam módulos da própria pasta (ex.: ModuleCacheDados)
    sys.path.insert(0, os.path.dirname(os.path.abspath(script_path)))
    
    # Carrega o módulo dinamicamente
    spec = importlib.util.spec_from_file_location(script_name, script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[script_name] = module
    
    # Executa o código do módulo (define imports, funções, etc.)
    spec.loader.exec_module(module)
    
    # Executa a função main() se ela existir
    if hasattr(module, "main"):
        module.main()
    else:
        print(f"[AVISO] Nenhuma função main() encontrada em {script_path}")

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    total = len(EXPERIMENTS)

    for idx, script_file in enumerate(EXPERIMENTS, start=1):
        script_path = os.path.join(base_dir, script_file)
        
        print("\n" + "=" * 80)
        print(f"[{idx}/{total}] EXECUTANDO EXPERIMENTO: {script_file}")
        print("=" * 80 + "\n")

        if not os.path.exists(script_path):
            print(f"[ERRO] Arquivo não encontrado: {script_path}")
            continue

        try:
            run_script(script_path)
        except Exception as e:
            print(f"[ERRO ALERTA] Falha na execução de {script_file}: {e}")

if __name__ == "__main__":
    main()