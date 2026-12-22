# Как запустить ClauseGuard на Mac

1. Распакуй архив. Открой папку проекта в VS Code.
2. Открой Terminal в этой папке. Создай виртуальное окружение:
   python3 -m venv .venv
3. Активируй его:
   source .venv/bin/activate
4. Установи библиотеки:
   python -m pip install -r requirements-legal.txt
5. Скачай исходные данные и базовые веса (файлы проверяются по SHA-256):
   python download_assets.py
6. Для показа готовой модели не обязательно переобучать:
   python predict.py --text "We may change these terms at any time without notice."
7. Чтобы повторить эксперименты, запусти последовательно:
   python run_experiment.py
   python analyze_results.py
   python finetune_legal.py
   python ensemble.py
   python finalize_results.py
   python evaluate_external.py
8. Открой ClauseGuard.ipynb в Jupyter/VS Code. Выбери Python из окружения .venv. В ноутбуке сохранены фактические результаты и графики. Более сложный эксперимент может занять десятки минут на CPU.

