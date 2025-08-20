# TelecomX_Survival_Churn

Repositorio alternativo: modelado de **tiempo hasta la cancelación (churn)** usando análisis de supervivencia.

## Objetivo
Modelar el *tiempo hasta la cancelación* de clientes de TelecomX usando análisis de supervivencia (Cox proportional hazards y Random Survival Forest).

## Estructura
- notebooks/01_survival_preprocessing.ipynb
- notebooks/02_cox_and_random_survival.ipynb
- src/preprocessing.py
- src/survival_models.py
- src/train_survival.py
- requirements.txt

## Instalación
```bash
pip install -r requirements.txt
```

## Ejemplo de uso
```bash
python src/train_survival.py --data data/telecomx.csv --out models/
```

## Evaluación
- Concordance index (C-index)
- Curvas de supervivencia por grupos

## Licencia
MIT
